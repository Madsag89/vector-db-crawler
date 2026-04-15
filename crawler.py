"""
Morrison MVP – Crawler
Crawls a website and extracts structured content from each page.
"""

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

console = Console()


@dataclass
class PageData:
    url: str
    title: str = ""
    meta_description: str = ""
    h1: str = ""
    h2s: list[str] = field(default_factory=list)
    h3s: list[str] = field(default_factory=list)
    body_text: str = ""
    word_count: int = 0
    internal_links: list[str] = field(default_factory=list)
    status_code: int = 200
    crawled_at: str = ""

    def to_chunk_text(self) -> str:
        """Combines page fields into a single text string for embedding."""
        parts = []
        if self.title:
            parts.append(f"Title: {self.title}")
        if self.meta_description:
            parts.append(f"Meta description: {self.meta_description}")
        if self.h1:
            parts.append(f"H1: {self.h1}")
        if self.h2s:
            parts.append(f"H2s: {' | '.join(self.h2s)}")
        if self.h3s:
            parts.append(f"H3s: {' | '.join(self.h3s)}")
        if self.body_text:
            parts.append(f"Content: {self.body_text[:3000]}")
        return "\n".join(parts)


class Crawler:
    def __init__(
        self,
        base_url: str,
        max_pages: int = 500,
        delay: float = 0.5,
        respect_robots: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.domain = urlparse(base_url).netloc
        self.max_pages = max_pages
        self.delay = delay
        self.respect_robots = respect_robots
        self.visited: set[str] = set()
        self.queue: list[str] = [base_url]
        self.pages: list[PageData] = []
        self.robot_parser: Optional[RobotFileParser] = None

        if respect_robots:
            self._load_robots_txt()

    def _load_robots_txt(self):
        robots_url = f"{self.base_url}/robots.txt"
        try:
            rp = RobotFileParser()
            rp.set_url(robots_url)
            rp.read()
            self.robot_parser = rp
            console.print(f"[dim]robots.txt loaded from {robots_url}[/dim]")
        except Exception:
            console.print(f"[yellow]Could not load robots.txt – proceeding without[/yellow]")

    def _is_allowed(self, url: str) -> bool:
        if self.robot_parser:
            return self.robot_parser.can_fetch("*", url)
        return True

    def _is_internal(self, url: str) -> bool:
        parsed = urlparse(url)
        return parsed.netloc == self.domain or parsed.netloc == ""

    def _normalize_url(self, url: str, base: str) -> Optional[str]:
        url = urljoin(base, url)
        parsed = urlparse(url)
        # Strip fragments and query strings for deduplication
        clean = parsed._replace(fragment="", query="").geturl()
        # Only crawl http/https
        if parsed.scheme not in ("http", "https"):
            return None
        # Only internal
        if parsed.netloc != self.domain:
            return None
        # Skip common non-content file types
        skip_ext = {".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
                    ".zip", ".exe", ".xml", ".json", ".css", ".js", ".ico"}
        if any(clean.lower().endswith(ext) for ext in skip_ext):
            return None
        return clean

    def _extract_page(self, url: str, html: str, status_code: int) -> PageData:
        soup = BeautifulSoup(html, "html.parser")

        # Remove noise
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
            tag.decompose()

        title = soup.title.get_text(strip=True) if soup.title else ""

        meta_desc_tag = soup.find("meta", attrs={"name": re.compile("description", re.I)})
        meta_description = meta_desc_tag.get("content", "").strip() if meta_desc_tag else ""

        h1_tag = soup.find("h1")
        h1 = h1_tag.get_text(strip=True) if h1_tag else ""
        h2s = [t.get_text(strip=True) for t in soup.find_all("h2")][:10]
        h3s = [t.get_text(strip=True) for t in soup.find_all("h3")][:10]

        body = soup.find("main") or soup.find("article") or soup.find("body")
        body_text = body.get_text(separator=" ", strip=True) if body else ""
        body_text = re.sub(r"\s+", " ", body_text).strip()
        word_count = len(body_text.split())

        # Collect internal links
        internal_links = []
        for a in soup.find_all("a", href=True):
            normalized = self._normalize_url(a["href"], url)
            if normalized:
                internal_links.append(normalized)

        return PageData(
            url=url,
            title=title,
            meta_description=meta_description,
            h1=h1,
            h2s=h2s,
            h3s=h3s,
            body_text=body_text,
            word_count=word_count,
            internal_links=list(set(internal_links)),
            status_code=status_code,
            crawled_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )

    async def crawl(self) -> list[PageData]:
        headers = {
            "User-Agent": "MorrisonBot/1.0 (SEO content intelligence; respectful crawler)",
        }

        async with httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=15.0,
        ) as client:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Crawling...", total=self.max_pages)

                while self.queue and len(self.pages) < self.max_pages:
                    url = self.queue.pop(0)

                    if url in self.visited:
                        continue
                    self.visited.add(url)

                    if not self._is_allowed(url):
                        console.print(f"[dim]Skipped (robots.txt): {url}[/dim]")
                        continue

                    try:
                        await asyncio.sleep(self.delay)
                        response = await client.get(url)
                        content_type = response.headers.get("content-type", "")

                        if "text/html" not in content_type:
                            continue

                        page = self._extract_page(url, response.text, response.status_code)
                        self.pages.append(page)

                        progress.update(
                            task,
                            advance=1,
                            description=f"Crawling... {len(self.pages)} pages | {url[:60]}",
                        )

                        # Enqueue discovered internal links
                        for link in page.internal_links:
                            if link not in self.visited and link not in self.queue:
                                self.queue.append(link)

                    except httpx.TimeoutException:
                        console.print(f"[yellow]Timeout: {url}[/yellow]")
                    except Exception as e:
                        console.print(f"[red]Error on {url}: {e}[/red]")

        console.print(f"\n[green]✓ Crawled {len(self.pages)} pages[/green]")
        return self.pages


async def crawl_site(base_url: str, max_pages: int = 500, delay: float = 0.5) -> list[PageData]:
    crawler = Crawler(base_url, max_pages=max_pages, delay=delay)
    return await crawler.crawl()
