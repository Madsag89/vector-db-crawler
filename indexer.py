"""
Morrison MVP – Indexer
Embeds page content using the Anthropic API and stores in ChromaDB.
"""

import json
import time
from typing import Optional

import openai
import chromadb
from chromadb.config import Settings
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from crawler import PageData

console = Console()

COLLECTION_NAME = "morrison_pages"
EMBED_MODEL = "text-embedding-3-small"  # OpenAI embedding model


def get_chroma_client(persist_dir: str = "./chroma_db") -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )


def get_or_create_collection(client: chromadb.ClientAPI, site_id: str) -> chromadb.Collection:
    collection_name = f"morrison_{site_id}"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


class Indexer:
    def __init__(self, site_id: str, persist_dir: str = "./chroma_db"):
        self.site_id = site_id
        self.client_chroma = get_chroma_client(persist_dir)
        self.collection = get_or_create_collection(self.client_chroma, site_id)
        self.openai = openai.OpenAI()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embeds a batch of texts using Anthropic's voyage embedding model.
        Falls back to a simple TF-IDF-like approach if API call fails.
        """
        try:
            response = self.openai.embeddings.create(
                model=EMBED_MODEL,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            console.print(f"[yellow]Embedding API error: {e}[/yellow]")
            console.print("[yellow]Falling back to hash-based embeddings (reduced quality)[/yellow]")
            # Fallback: simple hash-based pseudo-embeddings (128-dim)
            import hashlib
            embeddings = []
            for text in texts:
                h = hashlib.sha256(text.encode()).digest()
                vec = [(b / 255.0) * 2 - 1 for b in h] * 8  # 256 dims
                embeddings.append(vec[:128])
            return embeddings

    def index_pages(self, pages: list[PageData], batch_size: int = 10) -> int:
        """Indexes all pages into ChromaDB. Returns number of indexed pages."""
        indexed = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold green]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Indexing...", total=len(pages))

            for i in range(0, len(pages), batch_size):
                batch = pages[i : i + batch_size]

                texts = [p.to_chunk_text() for p in batch]
                ids = [f"{self.site_id}::{p.url}" for p in batch]
                metadatas = [
                    {
                        "url": p.url,
                        "title": p.title,
                        "meta_description": p.meta_description,
                        "h1": p.h1,
                        "word_count": p.word_count,
                        "crawled_at": p.crawled_at,
                        "h2s": json.dumps(p.h2s),
                        "h3s": json.dumps(p.h3s),
                        "internal_links": json.dumps(p.internal_links[:20]),
                    }
                    for p in batch
                ]

                embeddings = self._embed_texts(texts)

                # Upsert (safe to re-run)
                self.collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                )

                indexed += len(batch)
                progress.update(task, advance=len(batch), description=f"Indexing... {indexed}/{len(pages)} pages")
                time.sleep(0.1)  # Be gentle on the API

        console.print(f"\n[green]✓ Indexed {indexed} pages into ChromaDB[/green]")
        return indexed

    def get_stats(self) -> dict:
        count = self.collection.count()
        return {"site_id": self.site_id, "total_pages": count}

    def search(self, query: str, n_results: int = 10) -> list[dict]:
        """Semantic search across indexed pages."""
        embeddings = self._embed_texts([query])
        results = self.collection.query(
            query_embeddings=embeddings,
            n_results=min(n_results, self.collection.count()),
        )

        pages = []
        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            pages.append({
                "url": meta["url"],
                "title": meta["title"],
                "meta_description": meta["meta_description"],
                "h1": meta["h1"],
                "word_count": meta["word_count"],
                "h2s": json.loads(meta.get("h2s", "[]")),
                "document": results["documents"][0][i],
                "similarity": round(1 - distance, 4),
            })

        return pages

    def get_all_pages(self) -> list[dict]:
        """Returns all indexed pages as metadata dicts."""
        results = self.collection.get(include=["metadatas", "documents"])
        pages = []
        for i, meta in enumerate(results["metadatas"]):
            pages.append({
                "url": meta["url"],
                "title": meta["title"],
                "meta_description": meta["meta_description"],
                "h1": meta["h1"],
                "word_count": meta["word_count"],
                "h2s": json.loads(meta.get("h2s", "[]")),
                "document": results["documents"][i] if results.get("documents") else "",
            })
        return pages
