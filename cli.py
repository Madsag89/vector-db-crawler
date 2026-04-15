"""
Morrison MVP – CLI
Main command-line interface. Run this to start Morrison.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # Loads OPENAI_API_KEY from .env if present

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold white]Morrison[/bold white] [dim]SEO Content Intelligence[/dim]\n"
        "[dim]Powered by Claude · Built for SEO consultants[/dim]",
        border_style="blue",
        padding=(1, 4),
    ))


def get_site_id(url: str) -> str:
    """Derives a safe site ID from a URL."""
    domain = re.sub(r"https?://", "", url)
    domain = re.sub(r"[^a-zA-Z0-9]", "_", domain).strip("_")
    return domain[:40]


def show_main_menu():
    console.print("\n[bold]What would you like to do?[/bold]\n")
    console.print("  [cyan]1[/cyan]  Crawl & index a website")
    console.print("  [cyan]2[/cyan]  Chat with indexed site (RAG)")
    console.print("  [cyan]3[/cyan]  Detect keyword cannibalization")
    console.print("  [cyan]4[/cyan]  Generate content brief")
    console.print("  [cyan]5[/cyan]  Identify optimization candidates")
    console.print("  [cyan]6[/cyan]  Show indexed sites")
    console.print("  [cyan]q[/cyan]  Quit\n")


def select_site() -> tuple[str, str]:
    """Prompts user to select or enter a site."""
    chroma_path = Path("./chroma_db")

    existing_sites = []
    if chroma_path.exists():
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_path))
        try:
            collections = client.list_collections()
            existing_sites = [c.name.replace("morrison_", "") for c in collections if c.name.startswith("morrison_")]
        except Exception:
            pass

    if existing_sites:
        console.print("\n[bold]Indexed sites:[/bold]")
        for i, site in enumerate(existing_sites, 1):
            console.print(f"  [cyan]{i}[/cyan]  {site}")
        console.print(f"  [cyan]n[/cyan]  Enter a new URL\n")

        choice = Prompt.ask("Choose a site", default="1")

        if choice.lower() == "n":
            url = Prompt.ask("Enter website URL")
            site_id = get_site_id(url)
            return url, site_id
        else:
            try:
                idx = int(choice) - 1
                site_id = existing_sites[idx]
                url = f"https://{site_id.replace('_', '.')}"
                return url, site_id
            except (ValueError, IndexError):
                url = Prompt.ask("Enter website URL")
                site_id = get_site_id(url)
                return url, site_id
    else:
        url = Prompt.ask("Enter website URL")
        site_id = get_site_id(url)
        return url, site_id


async def run_crawl_and_index():
    from crawler import crawl_site
    from indexer import Indexer

    url = Prompt.ask("\n[bold]Enter the website URL to crawl[/bold]")
    if not url.startswith("http"):
        url = "https://" + url

    max_pages = int(Prompt.ask("Max pages to crawl", default="200"))
    delay = float(Prompt.ask("Delay between requests (seconds)", default="0.5"))

    site_id = get_site_id(url)
    console.print(f"\n[dim]Site ID: {site_id}[/dim]")

    # Crawl
    pages = await crawl_site(url, max_pages=max_pages, delay=delay)

    if not pages:
        console.print("[red]No pages crawled. Check the URL and try again.[/red]")
        return

    # Index
    console.print(f"\n[bold]Indexing {len(pages)} pages...[/bold]")
    indexer = Indexer(site_id)
    indexer.index_pages(pages)

    stats = indexer.get_stats()
    console.print(f"\n[green]✓ Done! {stats['total_pages']} pages indexed for {site_id}[/green]")


def run_chat():
    from indexer import Indexer
    from agent import MorrisonAgent

    _, site_id = select_site()
    indexer = Indexer(site_id)

    stats = indexer.get_stats()
    if stats["total_pages"] == 0:
        console.print("[yellow]No pages indexed for this site. Run option 1 first.[/yellow]")
        return

    console.print(f"\n[green]✓ {stats['total_pages']} pages loaded[/green]")
    console.print("[dim]Type your question. Type 'reset' to clear history, 'exit' to quit.\n[/dim]")

    agent = MorrisonAgent(indexer)

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")

            if user_input.lower() in ("exit", "quit", "q"):
                break
            elif user_input.lower() == "reset":
                agent.reset_conversation()
                continue
            elif not user_input.strip():
                continue

            agent.chat(user_input)

        except KeyboardInterrupt:
            break


def run_cannibalization():
    from indexer import Indexer
    from cannibalization import CannibalizationDetector, print_cannibalization_analysis

    _, site_id = select_site()
    indexer = Indexer(site_id)

    stats = indexer.get_stats()
    if stats["total_pages"] == 0:
        console.print("[yellow]No pages indexed. Run option 1 first.[/yellow]")
        return

    console.print("\n[bold]Cannibalization Detection[/bold]")
    console.print("  [cyan]1[/cyan]  Check a specific keyword")
    console.print("  [cyan]2[/cyan]  Full-site scan\n")

    choice = Prompt.ask("Choose", default="1")
    detector = CannibalizationDetector(indexer)

    if choice == "1":
        keyword = Prompt.ask("Enter keyword to check")
        analysis = detector.find_cannibalizing_pages(keyword)
        print_cannibalization_analysis(analysis)

        # Save report
        report_path = f"cannibalization_{site_id}_{keyword.replace(' ', '_')}.json"
        with open(report_path, "w") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        console.print(f"\n[dim]Report saved to {report_path}[/dim]")

    elif choice == "2":
        groups = detector.full_site_cannibalization_scan()

        if not groups:
            console.print("[green]No obvious cannibalization detected.[/green]")
            return

        table = Table(title="Potential Cannibalization Groups", show_lines=True)
        table.add_column("Seed Page", style="blue")
        table.add_column("Keyword", style="cyan")
        table.add_column("Overlapping Pages", style="yellow")

        for g in groups:
            overlaps = "\n".join([f"{p['url']} ({p['similarity']})" for p in g["overlapping_pages"]])
            table.add_row(g["seed_page"], g["seed_keyword"][:40], overlaps)

        console.print(table)

        report_path = f"cannibalization_fullsite_{site_id}.json"
        with open(report_path, "w") as f:
            json.dump(groups, f, indent=2, ensure_ascii=False)
        console.print(f"\n[dim]Full report saved to {report_path}[/dim]")


def run_content_brief():
    from indexer import Indexer
    from agent import MorrisonAgent

    _, site_id = select_site()
    indexer = Indexer(site_id)

    stats = indexer.get_stats()
    if stats["total_pages"] == 0:
        console.print("[yellow]No pages indexed. Run option 1 first.[/yellow]")
        return

    keyword = Prompt.ask("\nTarget keyword")
    target_url = Prompt.ask("Target URL (leave blank if new page)", default="")

    console.print("\n[bold]Generating content brief...[/bold]")
    agent = MorrisonAgent(indexer)
    brief = agent.generate_content_brief(keyword, target_url or None)

    if "error" in brief:
        console.print(f"[red]Error: {brief['error']}[/red]")
        return

    # Display
    console.print(f"\n[bold]Content Brief: {brief.get('keyword')}[/bold]")
    console.print(f"URL: [blue]{brief.get('target_url')}[/blue]")
    console.print(f"Title: {brief.get('recommended_title')}")
    console.print(f"H1: {brief.get('recommended_h1')}")
    console.print(f"Meta: {brief.get('meta_description')}")
    console.print(f"Intent: [cyan]{brief.get('search_intent')}[/cyan]")
    console.print(f"Word count target: {brief.get('word_count_target')}")

    console.print("\n[bold]Outline:[/bold]")
    for section in brief.get("outline", []):
        console.print(f"\n  [cyan]## {section['heading']}[/cyan]")
        for point in section.get("points", []):
            console.print(f"    • {point}")
        if section.get("notes"):
            console.print(f"    [dim]Note: {section['notes']}[/dim]")

    console.print("\n[bold]Internal Linking Opportunities:[/bold]")
    for link in brief.get("internal_linking_opportunities", []):
        console.print(f"  • [{link['anchor_text']}] → {link['target_url']}")

    console.print("\n[bold]Content Gaps:[/bold]")
    for gap in brief.get("content_gaps", []):
        console.print(f"  • {gap}")

    # Save
    brief_path = f"brief_{site_id}_{keyword.replace(' ', '_')}.json"
    with open(brief_path, "w") as f:
        json.dump(brief, f, indent=2, ensure_ascii=False)
    console.print(f"\n[dim]Brief saved to {brief_path}[/dim]")


def run_optimization_candidates():
    from indexer import Indexer
    from agent import MorrisonAgent

    _, site_id = select_site()
    indexer = Indexer(site_id)

    stats = indexer.get_stats()
    if stats["total_pages"] == 0:
        console.print("[yellow]No pages indexed. Run option 1 first.[/yellow]")
        return

    console.print(f"\n[bold]Analyzing {stats['total_pages']} pages for optimization opportunities...[/bold]\n")
    agent = MorrisonAgent(indexer)
    report = agent.identify_optimization_candidates()

    console.print(Markdown(report))

    report_path = f"optimization_{site_id}.md"
    with open(report_path, "w") as f:
        f.write(report)
    console.print(f"\n[dim]Report saved to {report_path}[/dim]")


def show_indexed_sites():
    from pathlib import Path
    import chromadb

    chroma_path = Path("./chroma_db")
    if not chroma_path.exists():
        console.print("[yellow]No indexed sites found.[/yellow]")
        return

    client = chromadb.PersistentClient(path=str(chroma_path))
    collections = client.list_collections()

    if not collections:
        console.print("[yellow]No indexed sites found.[/yellow]")
        return

    table = Table(title="Indexed Sites", show_lines=True)
    table.add_column("Site ID", style="blue")
    table.add_column("Pages", style="cyan")

    for col in collections:
        if col.name.startswith("morrison_"):
            site_id = col.name.replace("morrison_", "")
            count = col.count()
            table.add_row(site_id, str(count))

    console.print(table)


def main():
    print_banner()

    while True:
        show_main_menu()
        choice = Prompt.ask("Choice", default="1")

        if choice == "1":
            asyncio.run(run_crawl_and_index())
        elif choice == "2":
            run_chat()
        elif choice == "3":
            run_cannibalization()
        elif choice == "4":
            run_content_brief()
        elif choice == "5":
            run_optimization_candidates()
        elif choice == "6":
            show_indexed_sites()
        elif choice.lower() in ("q", "quit", "exit"):
            console.print("\n[dim]Goodbye.[/dim]\n")
            sys.exit(0)
        else:
            console.print("[yellow]Unknown option.[/yellow]")


if __name__ == "__main__":
    main()
