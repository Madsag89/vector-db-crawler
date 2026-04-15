"""
Morrison MVP – Cannibalization Detector
Identifies pages that semantically overlap and may compete for the same keywords.
"""

import json
from itertools import combinations
from typing import Optional

import openai
from rich.console import Console
from rich.table import Table

from indexer import Indexer

console = Console()

GPT_MODEL = "gpt-4o"


class CannibalizationDetector:
    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        self.openai = openai.OpenAI()

    def find_cannibalizing_pages(
        self,
        keyword: str,
        n_results: int = 10,
        similarity_threshold: float = 0.85,
    ) -> dict:
        """
        Finds pages that may cannibalize each other for a given keyword.
        Returns structured analysis with recommendations.
        """
        console.print(f"\n[bold]🔍 Searching for cannibalizing pages for:[/bold] [cyan]{keyword}[/cyan]\n")

        # Step 1: Semantic search for pages related to this keyword
        results = self.indexer.search(keyword, n_results=n_results)

        if not results:
            return {"keyword": keyword, "pages": [], "cannibalizing_pairs": [], "recommendation": "No pages found."}

        # Step 2: Show pages found
        table = Table(title=f"Pages matching '{keyword}'", show_lines=True)
        table.add_column("Score", style="cyan", width=8)
        table.add_column("URL", style="blue", no_wrap=False)
        table.add_column("Title", style="white")
        table.add_column("Words", style="dim", width=7)

        for p in results:
            table.add_row(
                str(p["similarity"]),
                p["url"],
                p["title"][:60],
                str(p["word_count"]),
            )
        console.print(table)

        # Step 3: Ask Claude to analyze cannibalization
        pages_summary = "\n".join(
            [
                f"- URL: {p['url']}\n  Title: {p['title']}\n  H1: {p['h1']}\n  H2s: {', '.join(p['h2s'][:4])}\n  Similarity score: {p['similarity']}"
                for p in results
            ]
        )

        prompt = f"""You are an expert SEO consultant analyzing keyword cannibalization.

Keyword being analyzed: "{keyword}"

The following pages from the website were found to be semantically related to this keyword:

{pages_summary}

Analyze whether these pages cannibalize each other for the keyword "{keyword}".

Return a JSON object with this structure:
{{
  "keyword": "{keyword}",
  "cannibalization_risk": "high|medium|low|none",
  "cannibalizing_groups": [
    {{
      "pages": ["url1", "url2"],
      "reason": "Why these pages compete",
      "primary_page": "url of the page that should rank",
      "action": "merge|redirect|differentiate|canonical|no-action"
    }}
  ],
  "recommendations": [
    "Actionable recommendation 1",
    "Actionable recommendation 2"
  ],
  "summary": "Brief summary of the situation"
}}

Only include pages that actually cannibalize each other. Be specific and actionable.
Return ONLY valid JSON, no markdown."""

        response = self.openai.chat.completions.create(
            model=GPT_MODEL,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            analysis = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            text = response.choices[0].message.content
            start = text.find("{")
            end = text.rfind("}") + 1
            analysis = json.loads(text[start:end]) if start != -1 else {}

        analysis["matched_pages"] = results
        return analysis

    def full_site_cannibalization_scan(self, top_n: int = 50) -> list[dict]:
        """
        Scans all indexed pages and finds potential cannibalization clusters
        without requiring a specific keyword input.
        """
        console.print("\n[bold]🔍 Running full-site cannibalization scan...[/bold]\n")

        all_pages = self.indexer.get_all_pages()

        if len(all_pages) < 2:
            console.print("[yellow]Need at least 2 pages to detect cannibalization.[/yellow]")
            return []

        # Use each page's H1/title as a "keyword" to check against others
        suspect_groups = []
        checked = set()

        for page in all_pages[:top_n]:
            keyword = page["h1"] or page["title"]
            if not keyword or keyword in checked:
                continue
            checked.add(keyword)

            results = self.indexer.search(keyword, n_results=5)
            high_similarity = [r for r in results if r["similarity"] > 0.88 and r["url"] != page["url"]]

            if high_similarity:
                group = {
                    "seed_page": page["url"],
                    "seed_keyword": keyword,
                    "overlapping_pages": [
                        {"url": r["url"], "title": r["title"], "similarity": r["similarity"]}
                        for r in high_similarity
                    ],
                }
                suspect_groups.append(group)

        return suspect_groups


def print_cannibalization_analysis(analysis: dict):
    """Pretty-prints a cannibalization analysis result."""
    console.print(f"\n[bold]Cannibalization Risk:[/bold] ", end="")

    risk = analysis.get("cannibalization_risk", "unknown")
    color = {"high": "red", "medium": "yellow", "low": "green", "none": "green"}.get(risk, "white")
    console.print(f"[{color}]{risk.upper()}[/{color}]")

    console.print(f"\n[bold]Summary:[/bold] {analysis.get('summary', '')}\n")

    groups = analysis.get("cannibalizing_groups", [])
    if groups:
        console.print("[bold]Cannibalizing Groups:[/bold]")
        for g in groups:
            console.print(f"\n  [yellow]Pages:[/yellow] {', '.join(g['pages'])}")
            console.print(f"  [dim]Reason:[/dim] {g['reason']}")
            console.print(f"  [green]Primary page:[/green] {g['primary_page']}")
            console.print(f"  [cyan]Action:[/cyan] {g['action'].upper()}")

    recs = analysis.get("recommendations", [])
    if recs:
        console.print("\n[bold]Recommendations:[/bold]")
        for r in recs:
            console.print(f"  • {r}")
