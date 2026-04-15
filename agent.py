"""
Morrison MVP – AI Agent
RAG-powered agent that uses indexed site content to answer questions,
generate content, and provide SEO recommendations.
"""

import json
from typing import Optional

import openai
from rich.console import Console
from rich.markdown import Markdown

from indexer import Indexer

console = Console()

GPT_MODEL = "gpt-4o"


SYSTEM_PROMPT = """You are Morrison, an expert SEO content intelligence assistant.

You have access to a website's indexed content via semantic search. When answering questions or generating content:
- Always ground your answers in the actual site content provided as context
- Be specific about which pages contain relevant information
- Give actionable SEO recommendations
- When generating content, match the site's existing tone and terminology
- Flag any gaps, inconsistencies, or cannibalization risks you notice
- Think like a senior SEO consultant with 10+ years of experience

Your capabilities:
1. Answer questions about the site's content
2. Identify content gaps and opportunities
3. Detect cannibalization
4. Generate SEO-optimized content briefs
5. Write content sections informed by existing pages
6. Analyze which pages need optimization
"""


class MorrisonAgent:
    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        self.openai = openai.OpenAI()
        self.conversation_history: list[dict] = []

    def _retrieve_context(self, query: str, n_results: int = 8) -> str:
        """Retrieves relevant pages from the index as context."""
        results = self.indexer.search(query, n_results=n_results)

        if not results:
            return "No relevant pages found in the index."

        context_parts = ["=== RELEVANT SITE PAGES ===\n"]
        for i, page in enumerate(results, 1):
            context_parts.append(
                f"[Page {i}] URL: {page['url']}\n"
                f"Title: {page['title']}\n"
                f"H1: {page['h1']}\n"
                f"H2s: {', '.join(page['h2s'][:5])}\n"
                f"Similarity: {page['similarity']}\n"
                f"Content excerpt:\n{page['document'][:600]}\n"
                f"{'─' * 60}"
            )

        return "\n".join(context_parts)

    def chat(self, user_message: str, stream: bool = True) -> str:
        """
        Single-turn or multi-turn chat with RAG context.
        Retrieves relevant pages and passes them as context to Claude.
        """
        # Retrieve context
        context = self._retrieve_context(user_message)

        # Build message with context injected
        message_with_context = f"""{context}

=== USER QUESTION ===
{user_message}

Answer based on the site content above. Be specific about URLs and page content."""

        self.conversation_history.append({
            "role": "user",
            "content": message_with_context,
        })

        if stream:
            full_response = ""
            console.print("\n[bold green]Morrison:[/bold green] ", end="")

            stream_obj = self.openai.chat.completions.create(
                model=GPT_MODEL,
                max_tokens=2000,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + self.conversation_history,
                stream=True,
            )
            for chunk in stream_obj:
                text = chunk.choices[0].delta.content or ""
                print(text, end="", flush=True)
                full_response += text

            print("\n")
            response_text = full_response
        else:
            response = self.openai.chat.completions.create(
                model=GPT_MODEL,
                max_tokens=2000,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + self.conversation_history,
            )
            response_text = response.choices[0].message.content

        self.conversation_history.append({
            "role": "assistant",
            "content": response_text,
        })

        return response_text

    def generate_content_brief(self, keyword: str, target_url: Optional[str] = None) -> dict:
        """
        Generates a full SEO content brief for a keyword,
        grounded in the site's existing content.
        """
        context = self._retrieve_context(keyword, n_results=6)

        prompt = f"""You are creating an SEO content brief for a page targeting the keyword: "{keyword}"
{"Target URL: " + target_url if target_url else ""}

Here is the existing site content related to this topic:
{context}

Generate a comprehensive SEO content brief as JSON:
{{
  "keyword": "{keyword}",
  "target_url": "{target_url or 'TBD'}",
  "recommended_title": "SEO-optimized page title (under 60 chars)",
  "recommended_h1": "H1 heading",
  "meta_description": "Meta description (under 155 chars)",
  "search_intent": "informational|commercial|transactional|navigational",
  "content_angle": "Unique angle for this content",
  "outline": [
    {{
      "heading": "H2 heading",
      "points": ["Key point 1", "Key point 2"],
      "notes": "What to cover, what to avoid"
    }}
  ],
  "internal_linking_opportunities": [
    {{
      "anchor_text": "suggested anchor",
      "target_url": "url from site",
      "placement": "where in the content"
    }}
  ],
  "content_gaps": ["Topics missing from existing pages"],
  "cannibalization_risk": "Pages that might compete + recommended action",
  "word_count_target": 1200,
  "tone_notes": "Notes on matching site tone"
}}

Return ONLY valid JSON."""

        response = self.openai.chat.completions.create(
            model=GPT_MODEL,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            text = response.choices[0].message.content
            start = text.find("{")
            end = text.rfind("}") + 1
            return json.loads(text[start:end])
        except Exception:
            return {"error": "Could not parse brief", "raw": response.choices[0].message.content}

    def identify_optimization_candidates(self, min_words: int = 100) -> str:
        """
        Analyzes all indexed pages and identifies which ones need optimization.
        Returns a prioritized list with recommendations.
        """
        all_pages = self.indexer.get_all_pages()

        if not all_pages:
            return "No pages indexed yet."

        # Build a summary of all pages for Claude to analyze
        pages_summary = "\n".join([
            f"- {p['url']} | Title: {p['title'][:50]} | H1: {p['h1'][:50]} | Words: {p['word_count']}"
            for p in all_pages[:80]  # Cap at 80 for token limits
        ])

        prompt = f"""You are an SEO consultant reviewing a website's content inventory.

Here are all indexed pages:
{pages_summary}

Identify the top pages that need SEO optimization. Prioritize by:
1. Missing or weak H1/title
2. Very low word count (thin content)
3. Missing meta description
4. Generic or duplicate titles
5. URLs that suggest important commercial/informational pages

Return a prioritized list with:
- URL
- Problem identified
- Recommended action
- Priority: high/medium/low

Format as a clear, actionable markdown report."""

        response = self.openai.chat.completions.create(
            model=GPT_MODEL,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.choices[0].message.content

    def reset_conversation(self):
        """Clears conversation history for a fresh start."""
        self.conversation_history = []
        console.print("[dim]Conversation reset.[/dim]")
