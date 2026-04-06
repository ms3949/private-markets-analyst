"""
main.py
=======
Private Markets News Intelligence Analyst
==========================================
A multi-agent pipeline that monitors private markets news, fact-checks claims
against the McKinsey Global Private Markets Report 2025 (RAG knowledge base),
scores articles for credibility and sentiment, and outputs a ranked briefing.

ARCHITECTURE
------------
[RAG Search] → Agent 1 (News Fetcher) → Agent 2 (Analyst + Scorer) → Agent 3 (Reporter)
                                              ↕
                                    [Function Calling Tools]
                                    - score_article()
                                    - get_fundraising_stats()
                                    - format_briefing_header()

REQUIREMENTS
------------
    pip install openai

USAGE
-----
    export OPENAI_API_KEY=your_key_here
    python3 main.py

    # Or pass a custom topic:
    python3 main.py "private credit direct lending 2025"
"""

import os
import sys
import json
import statistics
from openai import OpenAI

from rag_search import search_knowledge_base, format_context

# ── Configuration ─────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o-mini"
DEFAULT_TOPIC = "private equity fundraising trends 2025"

# ── Tool definitions (function calling metadata) ───────────────────────────────

tool_score_article = {
    "type": "function",
    "function": {
        "name": "score_article",
        "description": (
            "Scores a private markets news headline for credibility (0-10), "
            "sentiment (positive/negative/neutral), and topic relevance (0-10). "
            "Returns a structured scoring dict."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "headline": {
                    "type": "string",
                    "description": "The news headline to score."
                },
                "claim": {
                    "type": "string",
                    "description": "The key claim or statistic made in the article."
                },
                "rag_supported": {
                    "type": "boolean",
                    "description": "Whether the claim is supported by the McKinsey RAG knowledge base."
                }
            },
            "required": ["headline", "claim", "rag_supported"]
        }
    }
}

tool_get_fundraising_stats = {
    "type": "function",
    "function": {
        "name": "get_fundraising_stats",
        "description": (
            "Returns key fundraising statistics from the McKinsey 2025 report "
            "for a given asset class. Useful for grounding responses in verified data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "asset_class": {
                    "type": "string",
                    "enum": ["private_equity", "private_debt", "real_estate", "infrastructure", "all"],
                    "description": "The private markets asset class to retrieve stats for."
                }
            },
            "required": ["asset_class"]
        }
    }
}

tool_format_briefing_header = {
    "type": "function",
    "function": {
        "name": "format_briefing_header",
        "description": (
            "Formats a standardized briefing header for the final report output. "
            "Returns a formatted string with topic, date stamp, and source attribution."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "The topic of the briefing."
                },
                "num_articles": {
                    "type": "integer",
                    "description": "Number of articles analyzed."
                },
                "avg_credibility": {
                    "type": "number",
                    "description": "Average credibility score across all articles (0-10)."
                }
            },
            "required": ["topic", "num_articles", "avg_credibility"]
        }
    }
}

# ── Tool registry (Python implementations) ────────────────────────────────────

FUNDRAISING_STATS = {
    "private_equity": {
        "2024_total_bn": 589,
        "yoy_change_pct": -24.3,
        "trend": "Third consecutive year of decline",
        "buyout_bn": 376,
        "venture_bn": 102,
        "avg_months_to_close": 21.9,
    },
    "private_debt": {
        "2024_total_bn": 166,
        "yoy_change_pct": -22.1,
        "trend": "Fifth-largest year ever despite decline",
        "direct_lending_bn": 122,
        "mezzanine_bn": 10,
    },
    "real_estate": {
        "2024_total_bn": 104,
        "yoy_change_pct": -28.2,
        "trend": "Lowest annual total since 2012",
        "opportunistic_bn": 37,
    },
    "infrastructure": {
        "2024_total_bn": 106,
        "yoy_change_pct": -15.3,
        "trend": "Lowest in a decade; avg 26 months to close",
    },
    "all": {
        "private_equity_bn": 589,
        "private_debt_bn": 166,
        "real_estate_bn": 104,
        "infrastructure_bn": 106,
        "total_private_markets_aum_tn": 22,
        "note": "Figures from McKinsey Global Private Markets Report 2025",
    }
}


def score_article(headline: str, claim: str, rag_supported: bool) -> dict:
    """Score a news article for credibility, sentiment, and relevance."""
    # Credibility: base score adjusted by RAG support
    base_credibility = 6.5
    if rag_supported:
        credibility = min(10.0, base_credibility + 2.0)
    else:
        credibility = max(1.0, base_credibility - 2.0)

    # Sentiment: simple keyword heuristic
    negative_words = ["decline", "fall", "drop", "slump", "worst", "lowest", "retreat", "backlog", "struggle"]
    positive_words = ["rebound", "surge", "grow", "rise", "record", "strong", "improve", "outperform"]
    claim_lower = (headline + " " + claim).lower()

    neg_hits = sum(1 for w in negative_words if w in claim_lower)
    pos_hits = sum(1 for w in positive_words if w in claim_lower)

    if pos_hits > neg_hits:
        sentiment = "positive"
    elif neg_hits > pos_hits:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    # Relevance: private markets keywords
    pm_keywords = ["private equity", "fundraising", "buyout", "venture", "pe", "lp", "gp",
                   "private credit", "direct lending", "secondaries", "infrastructure", "aum",
                   "dry powder", "irr", "exit", "portfolio"]
    relevance_hits = sum(1 for w in pm_keywords if w in claim_lower)
    relevance = min(10.0, 3.0 + relevance_hits * 1.2)

    return {
        "credibility_score": round(credibility, 1),
        "sentiment": sentiment,
        "relevance_score": round(relevance, 1),
        "rag_grounded": rag_supported,
    }


def get_fundraising_stats(asset_class: str) -> dict:
    """Return fundraising statistics for a given asset class."""
    return FUNDRAISING_STATS.get(asset_class, {"error": f"Unknown asset class: {asset_class}"})


def format_briefing_header(topic: str, num_articles: int, avg_credibility: float) -> str:
    """Format a standardized header for the intelligence briefing."""
    from datetime import date
    credibility_label = (
        "HIGH" if avg_credibility >= 7.5
        else "MEDIUM" if avg_credibility >= 5.0
        else "LOW"
    )
    return (
        f"╔══════════════════════════════════════════════════════════════╗\n"
        f"║   PRIVATE MARKETS INTELLIGENCE BRIEFING                     ║\n"
        f"╠══════════════════════════════════════════════════════════════╣\n"
        f"║  Topic    : {topic[:48]:<48} ║\n"
        f"║  Date     : {str(date.today()):<48} ║\n"
        f"║  Articles : {str(num_articles):<48} ║\n"
        f"║  Avg Cred : {f'{avg_credibility:.1f}/10 ({credibility_label})':<48} ║\n"
        f"║  Source   : McKinsey Global Private Markets Report 2025      ║\n"
        f"╚══════════════════════════════════════════════════════════════╝"
    )


# ── Tool dispatch ──────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "score_article": score_article,
    "get_fundraising_stats": get_fundraising_stats,
    "format_briefing_header": format_briefing_header,
}

ALL_TOOLS = [tool_score_article, tool_get_fundraising_stats, tool_format_briefing_header]


def run_tool_calls(tool_calls) -> list[dict]:
    """Execute all tool calls from an OpenAI response and return results."""
    results = []
    for tc in tool_calls:
        fn_name = tc.function.name
        args = json.loads(tc.function.arguments)
        fn = TOOL_REGISTRY.get(fn_name)
        if fn:
            output = fn(**args)
        else:
            output = {"error": f"Tool '{fn_name}' not found"}
        results.append({
            "tool_call_id": tc.id,
            "name": fn_name,
            "args": args,
            "output": output,
        })
        print(f"  🔧 Tool called: {fn_name}({', '.join(f'{k}={repr(v)[:40]}' for k,v in args.items())})")
        print(f"     → {json.dumps(output)[:120]}")
    return results


def run_agent(client: OpenAI, system_prompt: str, user_message: str,
              agent_name: str, tools: list = None) -> tuple[str, list]:
    """
    Run a single agent with optional tool calling support.
    Returns (text_response, tool_results).
    """
    print(f"\n{'─'*60}")
    print(f"  {agent_name}")
    print(f"{'─'*60}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    tool_results = []

    if tools:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        # Handle tool calls if any were made
        if msg.tool_calls:
            tool_results = run_tool_calls(msg.tool_calls)

            # Build tool result messages for follow-up
            messages.append(msg)
            for tr in tool_results:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tr["tool_call_id"],
                    "content": json.dumps(tr["output"]),
                })

            # Final response after tool results
            follow_up = client.chat.completions.create(
                model=MODEL,
                messages=messages,
            )
            text = follow_up.choices[0].message.content
        else:
            text = msg.content or ""
    else:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
        )
        text = response.choices[0].message.content or ""

    print(f"\n{text[:800]}{'...' if len(text) > 800 else ''}")
    return text, tool_results


# ── MAIN PIPELINE ──────────────────────────────────────────────────────────────

def run_pipeline(topic: str = DEFAULT_TOPIC):
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    client = OpenAI(api_key=OPENAI_API_KEY)

    print("\n" + "="*60)
    print("  PRIVATE MARKETS NEWS INTELLIGENCE ANALYST")
    print("="*60)
    print(f"  Topic: {topic}")

    # ── STEP 0: RAG Retrieval ───────────────────────────────────────────────
    print("\n[RAG] Searching McKinsey knowledge base...")
    rag_results = search_knowledge_base(topic, top_n=3)
    rag_context = format_context(rag_results)
    print(f"  ✓ Retrieved {len(rag_results)} relevant document(s)")

    # ── AGENT 1: News Fetcher ───────────────────────────────────────────────
    agent1_system = """You are a private markets news analyst specializing in fundraising,
dealmaking, and LP/GP dynamics. Given a topic and verified background context from McKinsey,
produce 5 recent news items relevant to the topic.

For each item, format exactly as:
HEADLINE: [headline text]
CLAIM: [the key quantitative or factual claim]
SOURCE: [plausible outlet: e.g. Bloomberg, Financial Times, Preqin, PEI Media]
---

Be realistic — base headlines on actual 2024-2025 private markets trends."""

    agent1_user = f"""Topic: {topic}

McKinsey background context (use to inform realistic headlines):
{rag_context}

Generate 5 realistic recent news items on this topic."""

    agent1_output, _ = run_agent(
        client, agent1_system, agent1_user,
        "Agent 1: News Fetcher", tools=None
    )

    # ── AGENT 2: Analyst + Scorer (with function calling) ──────────────────
    agent2_system = """You are a private markets research analyst. You receive news headlines
and must:
1. Use the score_article tool to score each of the 5 headlines for credibility, sentiment,
   and relevance. Call the tool once per headline.
2. Use the get_fundraising_stats tool to retrieve verified statistics for the relevant
   asset class. Call it once.
3. After all tool calls, produce a structured analysis with:
   - A 2-sentence synthesis of the overall narrative
   - Per-article scores (credibility, sentiment, relevance, RAG-grounded: yes/no)
   - One key theme that emerges from the headlines

Format your final output clearly with ### headers."""

    agent2_user = f"""Here are the 5 news items to analyze:

{agent1_output}

RAG knowledge base context (use rag_supported=True if headline aligns with these facts):
{rag_context}

Score each article using the score_article tool, then retrieve stats with get_fundraising_stats,
then write your structured analysis."""

    agent2_output, agent2_tool_results = run_agent(
        client, agent2_system, agent2_user,
        "Agent 2: Analyst + Scorer", tools=ALL_TOOLS
    )

    # Extract scores for the briefing header
    scores = [
        tr["output"].get("credibility_score", 5.0)
        for tr in agent2_tool_results
        if tr["name"] == "score_article"
    ]
    avg_credibility = round(statistics.mean(scores), 1) if scores else 5.0
    num_articles = len(scores) if scores else 5

    # ── AGENT 3: Reporter (with format_briefing_header tool call) ──────────
    agent3_system = """You are a professional private markets intelligence reporter.
You receive an analysis from a research analyst and must:
1. Call the format_briefing_header tool to generate the report header.
2. Write a final, polished intelligence briefing that includes:
   - The formatted header (paste it verbatim)
   - ## EXECUTIVE SUMMARY (2-3 sentences)
   - ## KEY FINDINGS (bullet points, ranked by credibility score highest first)
   - ## MARKET CONTEXT (how findings relate to McKinsey-verified 2024 trends)
   - ## ANALYST NOTE (1 sentence caveat about synthetic news nature)

Write in a professional, Bloomberg Terminal-style voice. Be concise and data-driven."""

    agent3_user = f"""Here is the analyst's scored assessment:

{agent2_output}

Topic: {topic}
Number of articles analyzed: {num_articles}
Average credibility score: {avg_credibility}

Call format_briefing_header first, then write the full briefing."""

    agent3_output, _ = run_agent(
        client, agent3_system, agent3_user,
        "Agent 3: Reporter", tools=[tool_format_briefing_header]
    )

    # ── Final Output ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL INTELLIGENCE BRIEFING")
    print("="*60)
    print(agent3_output)

    return {
        "topic": topic,
        "rag_docs_retrieved": len(rag_results),
        "articles_scored": num_articles,
        "avg_credibility": avg_credibility,
        "briefing": agent3_output,
    }


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_TOPIC
    run_pipeline(topic)
