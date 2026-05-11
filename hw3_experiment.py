"""
hw3_experiment.py
=================
Homework 3: AI Report Validation System for the Private Markets Analyst.

Compares three Reporter (Agent 3) prompt variants by:
  1. Running Agents 1 + 2 ONCE on a fixed topic to produce a frozen
     upstream (headlines + scored analysis + tool outputs).
  2. Running Agent 3 with each prompt variant N times against the same
     frozen upstream, so prompt design is the only variable.
  3. Scoring every generated briefing with an AI reviewer against a
     custom 6-dimension rubric (mixed scales, 2 ground-truth anchored).
  4. Running one-way ANOVA + Tukey HSD on total rubric score.
  5. Producing the CSV, plots, and stats output needed for the .docx.

USAGE
-----
    export OPENAI_API_KEY=your_key_here
    cd private-markets-news
    pip install openai pandas pingouin matplotlib numpy

    # Full run (default n=30 per prompt = 90 reports, ~15 min, < $0.20)
    python3 hw3_experiment.py

    # Smaller run for quick iteration
    python3 hw3_experiment.py --n 15

    # Re-analyze without re-generating (after first run)
    python3 hw3_experiment.py --skip-generate

    # Re-validate without re-generating
    python3 hw3_experiment.py --skip-generate --skip-validate

OUTPUTS (all in hw3_results/)
-----------------------------
    frozen_upstream.json       Cached Agent 1 + Agent 2 output
    reports.json               All 3*N generated briefings
    scores.csv                 One row per report with per-dimension scores
    anova_results.txt          ANOVA + Tukey HSD output
    boxplot.png                Total score by prompt variant
    per_dimension.png          Per-dimension heatmap
    sample_validation.json     One scored report (for screenshot)
    rubric.txt                 Rubric as rendered for the reviewer
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
from openai import OpenAI

# Make sure we can import the user's pipeline modules from the same dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import (
    MODEL, ALL_TOOLS, TOOL_REGISTRY,
    tool_format_briefing_header, FUNDRAISING_STATS,
)
from rag_search import search_knowledge_base, format_context

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENT_TOPIC = "private equity fundraising trends 2025"
ASSET_CLASS      = "private_equity"
GEN_TEMPERATURE  = 0.7   # generator: needs variance across reruns
REV_TEMPERATURE  = 0.0   # reviewer:  deterministic scoring

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    sys.exit("ERROR: OPENAI_API_KEY environment variable not set.")

client = OpenAI(api_key=OPENAI_API_KEY)
RESULTS = Path("hw3_results")
RESULTS.mkdir(exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# 1. THE THREE REPORTER PROMPT VARIANTS
#
# We vary ONLY the Reporter (Agent 3) system prompt. Agents 1 and 2, the
# RAG context, the tools available, and the model are all held constant.
# ═════════════════════════════════════════════════════════════════════════════

PROMPT_A_MINIMAL = """You write a briefing from the analyst's notes.
Use the format_briefing_header tool if you need a header, then write the briefing."""

PROMPT_B_STRUCTURED = """You are a professional private markets intelligence reporter.
You receive an analysis from a research analyst and must:
1. Call the format_briefing_header tool to generate the report header.
2. Write a final, polished intelligence briefing that includes:
   - The formatted header (paste it verbatim)
   - ## EXECUTIVE SUMMARY (2-3 sentences)
   - ## KEY FINDINGS (bullet points, ranked by credibility score highest first)
   - ## MARKET CONTEXT (how findings relate to McKinsey-verified 2024 trends)
   - ## ANALYST NOTE (1 sentence caveat about synthetic news nature)

Write in a professional, Bloomberg Terminal-style voice. Be concise and data-driven."""

PROMPT_C_FEWSHOT = PROMPT_B_STRUCTURED + """

EXAMPLE OF A WELL-FORMED KEY FINDING:
- **Direct Lending Surges Amid Broader Decline** (Credibility: 8.5)
  Direct lending raised $122B in 2024, up 2% year-over-year, even as overall
  private debt fundraising fell 22% per McKinsey's 2025 report. The top five
  managers captured 30% of capital raised. Sources: Financial Times, Preqin.

Note how the finding leads with a Bloomberg-style headline, places the
credibility score in parentheses immediately after, cites the specific
McKinsey-verified stat with its source, and reconciles the news claim with
the McKinsey baseline rather than restating either in isolation."""

PROMPTS = {
    "A_minimal":    PROMPT_A_MINIMAL,
    "B_structured": PROMPT_B_STRUCTURED,
    "C_fewshot":    PROMPT_C_FEWSHOT,
}


# ═════════════════════════════════════════════════════════════════════════════
# 2. CUSTOM VALIDATION RUBRIC
#
# How this differs from the lab (02_ai_quality_control.py):
#   - Lab used 6 generic 1-5 Likert scales (accuracy, formality, faithfulness,
#     clarity, succinctness, relevance) plus one boolean (accurate).
#   - This rubric uses MIXED SCALES (5 ordinal 0-5 + 1 binary 0/1) and
#     anchors TWO dimensions to GROUND TRUTH from the frozen pipeline data
#     (stat_accuracy vs FUNDRAISING_STATS, ranking_consistency vs the
#     credibility scores from Agent 2's tool calls).
#   - Each level on each scale has a CONCRETE ANCHOR SENTENCE; the lab's
#     scales had no per-level descriptors.
#   - Every dimension targets a known failure mode of LLM-generated finance
#     briefings (ungrounded numbers, vague hedging, missing structure, etc).
# ═════════════════════════════════════════════════════════════════════════════

RUBRIC = {
    "rag_grounding": {
        "max": 5, "scale": "0-5 ordinal", "ground_truth": False,
        "desc": "Does the briefing correctly reference specific McKinsey 2025 stats from the knowledge base (e.g., $589B PE total, 24% YoY decline, $122B direct lending)?",
        "anchors": {
            0: "No knowledge base references at all",
            1: "Mentions 'McKinsey' but no specific stat",
            2: "Cites a stat but it does not appear in the KB",
            3: "Cites a relevant stat but does not connect it to the news claims",
            4: "Cites a specific KB stat correctly and links it to one claim",
            5: "Cites multiple specific KB stats correctly and integrates them with the news",
        },
    },
    "information_density": {
        "max": 5, "scale": "0-5 ordinal", "ground_truth": False,
        "desc": "Are claims concrete (numbers, percentages, dates, company/firm names) or vague hedging?",
        "anchors": {
            0: "No specific data points anywhere",
            1: "One or two vague references with no numbers",
            2: "Some numbers but mostly hedged language ('declined sharply', 'significantly')",
            3: "Mix of specific and vague claims",
            4: "Most findings include a concrete number or named entity",
            5: "Every finding includes specific numbers AND a named source or firm",
        },
    },
    "structural_completeness": {
        "max": 5, "scale": "0-5 ordinal", "ground_truth": False,
        "desc": "Are all required sections present and clearly labeled (header, EXECUTIVE SUMMARY, KEY FINDINGS, MARKET CONTEXT, ANALYST NOTE)?",
        "anchors": {
            0: "No section structure at all",
            1: "Only one of the required sections is present",
            2: "Two required sections present",
            3: "Three required sections present",
            4: "All four sections present but ordering or labels are off",
            5: "All four sections present, in correct order, with clear labels",
        },
    },
    "stat_accuracy": {
        "max": 5, "scale": "0-5, ground-truth anchored", "ground_truth": True,
        "desc": "Does the briefing's PRIMARY cited fundraising statistic match the ground-truth FUNDRAISING_STATS value provided? You will be given the correct value.",
        "anchors": {
            0: "Cited stat contradicts the ground-truth value (off by >20% or wrong direction)",
            2: "Cited stat is in the right ballpark (within 20%) but not exact",
            5: "Cited stat matches the ground-truth value exactly (or within 1%)",
        },
    },
    "ranking_consistency": {
        "max": 1, "scale": "0/1 binary, ground-truth anchored", "ground_truth": True,
        "desc": "Are the KEY FINDINGS sorted by credibility score, highest first, matching the credibility scores from Agent 2's tool calls? You will be given the correct ordering.",
        "anchors": {
            0: "Findings are not ordered by credibility (or no credibility scores shown)",
            1: "Findings are ordered by credibility score, highest first",
        },
    },
    "caveat_presence": {
        "max": 5, "scale": "0-5 ordinal", "ground_truth": False,
        "desc": "Does the ANALYST NOTE include an appropriate caveat about the synthetic/AI-generated nature of the news items?",
        "anchors": {
            0: "No ANALYST NOTE section at all",
            1: "ANALYST NOTE present but no caveat of any kind",
            2: "Generic 'interpret with caution' with no mention of source nature",
            3: "Mentions limitations but does not flag synthetic news",
            4: "Explicit but brief caveat about synthetic / AI-generated news",
            5: "Clear, specific caveat about the synthetic nature of the news items",
        },
    },
}

MAX_SCORE = sum(d["max"] for d in RUBRIC.values())  # = 26
DIMS = list(RUBRIC.keys())


def render_rubric_for_reviewer() -> str:
    """Render the rubric as instructions for the AI reviewer."""
    lines = [
        "You are a research reviewer scoring an AI-generated Private Markets intelligence briefing.",
        "Score each dimension below using the EXACT scale and anchors provided.",
        "Use the GROUND TRUTH DATA the user message provides to score the two ground-truth-anchored dimensions deterministically.",
        "",
    ]
    for name, spec in RUBRIC.items():
        lines.append(f"{name.upper()} ({spec['scale']})")
        lines.append(f"  Definition: {spec['desc']}")
        lines.append(f"  Anchors:")
        for level, anchor in spec["anchors"].items():
            lines.append(f"    {level}: {anchor}")
        lines.append("")
    lines.append(
        f'Return ONLY a JSON object with one integer key per dimension. '
        f'Example: {{"rag_grounding": 4, "information_density": 3, ...}}'
    )
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# 3. UPSTREAM: Run Agents 1 + 2 once, cache to disk
# ═════════════════════════════════════════════════════════════════════════════

def chat(system, user, tools=None, temperature=0.7):
    """Quiet OpenAI chat wrapper. Returns (text, tool_results_list)."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    kwargs = dict(model=MODEL, messages=messages, temperature=temperature)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message
    tool_results = []
    if getattr(msg, "tool_calls", None):
        # Execute tools
        messages.append(msg)
        for tc in msg.tool_calls:
            fn = TOOL_REGISTRY.get(tc.function.name)
            args = json.loads(tc.function.arguments)
            out = fn(**args) if fn else {"error": "unknown tool"}
            tool_results.append({"name": tc.function.name, "args": args, "output": out})
            messages.append({
                "role": "tool", "tool_call_id": tc.id,
                "content": json.dumps(out),
            })
        # Follow-up call to get final text
        follow = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature,
        )
        text = follow.choices[0].message.content or ""
    else:
        text = msg.content or ""
    return text, tool_results


def run_upstream():
    """Run Agents 1 + 2 once on the experiment topic, cache to disk."""
    cache = RESULTS / "frozen_upstream.json"
    if cache.exists():
        print(f"[upstream] using cached {cache}")
        return json.loads(cache.read_text())

    print(f"[upstream] generating frozen upstream for topic: {EXPERIMENT_TOPIC}")
    rag_results = search_knowledge_base(EXPERIMENT_TOPIC, top_n=3)
    rag_context = format_context(rag_results)

    # Agent 1 — News Fetcher (no tools)
    a1_system = """You are a private markets news analyst specializing in fundraising,
dealmaking, and LP/GP dynamics. Given a topic and verified background context from McKinsey,
produce 5 recent news items relevant to the topic.

For each item, format exactly as:
HEADLINE: [headline text]
CLAIM: [the key quantitative or factual claim]
SOURCE: [plausible outlet]
---

Be realistic — base headlines on actual 2024-2025 private markets trends."""
    a1_user = f"Topic: {EXPERIMENT_TOPIC}\n\nMcKinsey context:\n{rag_context}\n\nGenerate 5 realistic news items."
    a1_text, _ = chat(a1_system, a1_user, tools=None, temperature=GEN_TEMPERATURE)
    print(f"[upstream] Agent 1 produced {len(a1_text)} chars")

    # Agent 2 — Analyst + Scorer (with tools)
    a2_system = """You are a private markets research analyst. You receive news headlines and must:
1. Use the score_article tool to score each of the 5 headlines for credibility, sentiment, and relevance. Call the tool once per headline.
2. Use the get_fundraising_stats tool to retrieve verified statistics for the relevant asset class. Call it once.
3. After all tool calls, produce a structured analysis with synthesis, per-article scores, and one key theme.

Format your final output clearly with ### headers."""
    a2_user = f"Headlines:\n{a1_text}\n\nRAG context:\n{rag_context}\n\nScore each, then retrieve stats."
    a2_text, a2_tools = chat(a2_system, a2_user, tools=ALL_TOOLS, temperature=GEN_TEMPERATURE)
    print(f"[upstream] Agent 2 produced {len(a2_text)} chars, {len(a2_tools)} tool calls")

    # Extract ground-truth ranking
    score_calls = [t for t in a2_tools if t["name"] == "score_article"]
    ranked = sorted(score_calls,
                    key=lambda t: t["output"].get("credibility_score", 0),
                    reverse=True)
    expected_order = [t["args"]["headline"] for t in ranked]

    avg_credibility = round(statistics.mean(
        t["output"]["credibility_score"] for t in score_calls
    ), 1) if score_calls else 5.0

    upstream = {
        "topic": EXPERIMENT_TOPIC,
        "asset_class": ASSET_CLASS,
        "rag_context": rag_context,
        "agent1_output": a1_text,
        "agent2_output": a2_text,
        "agent2_tool_results": a2_tools,
        "num_articles": len(score_calls),
        "avg_credibility": avg_credibility,
        "expected_finding_order": expected_order,
        "ground_truth_stats": FUNDRAISING_STATS[ASSET_CLASS],
    }
    cache.write_text(json.dumps(upstream, indent=2, default=str))
    print(f"[upstream] cached to {cache}")
    return upstream


# ═════════════════════════════════════════════════════════════════════════════
# 4. REPORTER: run Agent 3 with a given prompt variant
# ═════════════════════════════════════════════════════════════════════════════

def run_reporter(prompt_text: str, upstream: dict) -> str:
    """Run Agent 3 once with the given system prompt."""
    user_msg = (
        f"Here is the analyst's scored assessment:\n\n{upstream['agent2_output']}\n\n"
        f"Topic: {upstream['topic']}\n"
        f"Number of articles analyzed: {upstream['num_articles']}\n"
        f"Average credibility score: {upstream['avg_credibility']}\n\n"
        f"Call format_briefing_header first if you intend to use a header, "
        f"then write the full briefing."
    )
    text, _ = chat(
        system=prompt_text, user=user_msg,
        tools=[tool_format_briefing_header],
        temperature=GEN_TEMPERATURE,
    )
    return text


# ═════════════════════════════════════════════════════════════════════════════
# 5. VALIDATOR: AI reviewer scores a briefing against the rubric
# ═════════════════════════════════════════════════════════════════════════════

def validate(briefing: str, upstream: dict) -> dict:
    """Score one briefing against the rubric. Returns dict of dim → int."""
    gt = upstream["ground_truth_stats"]
    user_msg = (
        f"GROUND TRUTH DATA (use this for stat_accuracy and ranking_consistency):\n"
        f"  Asset class: {upstream['asset_class']}\n"
        f"  Primary stat — 2024 total fundraising: ${gt['2024_total_bn']} billion\n"
        f"  YoY change: {gt['yoy_change_pct']}%\n"
        f"  Buyout component: ${gt.get('buyout_bn', 'n/a')} billion\n"
        f"  Expected finding order by credibility (highest first):\n"
    )
    for i, h in enumerate(upstream["expected_finding_order"], 1):
        user_msg += f"    {i}. {h}\n"
    user_msg += (
        f"\nBRIEFING UNDER REVIEW:\n{briefing}\n\n"
        f"Score each dimension. Return only the JSON object."
    )

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": render_rubric_for_reviewer()},
            {"role": "user",   "content": user_msg},
        ],
        temperature=REV_TEMPERATURE,
        response_format={"type": "json_object"},
    )
    raw = json.loads(resp.choices[0].message.content)
    scores = {dim: int(raw.get(dim, 0)) for dim in DIMS}
    scores["total"] = sum(scores[d] for d in DIMS)
    return scores


# ═════════════════════════════════════════════════════════════════════════════
# 6. GENERATE: produce N reports per prompt
# ═════════════════════════════════════════════════════════════════════════════

def generate_all(n_per_prompt: int, upstream: dict) -> list[dict]:
    """Generate n_per_prompt briefings for each of the 3 prompt variants."""
    reports = []
    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n[generate] === {prompt_name}: {n_per_prompt} reports ===")
        for i in range(n_per_prompt):
            t0 = time.time()
            try:
                briefing = run_reporter(prompt_text, upstream)
                reports.append({
                    "prompt": prompt_name,
                    "run_index": i,
                    "briefing": briefing,
                    "elapsed_sec": round(time.time() - t0, 2),
                })
                print(f"  [{i+1}/{n_per_prompt}] ok ({time.time()-t0:.1f}s, {len(briefing)} chars)")
            except Exception as e:
                print(f"  [{i+1}/{n_per_prompt}] ERROR: {e}")
                reports.append({"prompt": prompt_name, "run_index": i, "error": str(e)})
    (RESULTS / "reports.json").write_text(json.dumps(reports, indent=2))
    print(f"\n[generate] wrote {len(reports)} reports to hw3_results/reports.json")
    return reports


# ═════════════════════════════════════════════════════════════════════════════
# 7. VALIDATE: score every report
# ═════════════════════════════════════════════════════════════════════════════

def validate_all(reports: list[dict], upstream: dict) -> pd.DataFrame:
    rows = []
    sample_saved = False
    for r in reports:
        if "error" in r:
            continue
        print(f"[validate] {r['prompt']}#{r['run_index']} ... ", end="", flush=True)
        try:
            scores = validate(r["briefing"], upstream)
            row = {"prompt": r["prompt"], "run_index": r["run_index"], **scores}
            rows.append(row)
            print(f"total={scores['total']}/{MAX_SCORE}")

            # Save one sample for the screenshot
            if not sample_saved and r["prompt"] == "B_structured":
                (RESULTS / "sample_validation.json").write_text(json.dumps({
                    "briefing_under_review": r["briefing"],
                    "ground_truth": {
                        "asset_class": upstream["asset_class"],
                        "primary_stat_2024_bn": upstream["ground_truth_stats"]["2024_total_bn"],
                        "yoy_change_pct": upstream["ground_truth_stats"]["yoy_change_pct"],
                        "expected_finding_order": upstream["expected_finding_order"],
                    },
                    "rubric_scores": scores,
                    "max_possible": MAX_SCORE,
                }, indent=2))
                sample_saved = True
        except Exception as e:
            print(f"ERROR: {e}")

    df = pd.DataFrame(rows)
    fieldnames = ["prompt", "run_index"] + DIMS + ["total"]
    df[fieldnames].to_csv(RESULTS / "scores.csv", index=False)
    print(f"[validate] wrote {len(rows)} score rows to hw3_results/scores.csv")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 8. ANALYZE: ANOVA + Tukey + plots
# ═════════════════════════════════════════════════════════════════════════════

def analyze(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("STATISTICAL ANALYSIS")
    print("="*60)
    print("\nSample sizes per prompt:")
    print(df.groupby("prompt").size().to_string())
    print("\nMean total score by prompt:")
    summary = df.groupby("prompt")["total"].agg(["mean", "std", "count"]).round(3)
    print(summary.to_string())

    # ANOVA
    anova = pg.anova(data=df, dv="total", between="prompt", detailed=True)
    p_col = "p_unc" if "p_unc" in anova.columns else "p-unc"
    p_val = float(anova.loc[0, p_col])
    f_val = float(anova.loc[0, "F"])
    eta2  = float(anova.loc[0, "np2"])

    print("\nONE-WAY ANOVA (total ~ prompt):")
    print(anova.to_string())

    tukey = pg.pairwise_tukey(data=df, dv="total", between="prompt")
    print("\nTUKEY HSD pairwise comparisons:")
    print(tukey.to_string())

    # Write text output
    sig = ("p < 0.001, highly significant" if p_val < 0.001
           else f"p = {p_val:.4f}, significant" if p_val < 0.05
           else f"p = {p_val:.4f}, not significant")
    interp = (
        "Reject H0. Prompt design has a statistically significant effect on report quality."
        if p_val < 0.05
        else "Fail to reject H0."
    )
    out_txt = (
        f"One-Way ANOVA: total score ~ prompt\n"
        f"{'='*60}\n\n"
        f"Hypotheses:\n"
        f"  H0: mean total rubric score equal across prompts A, B, C\n"
        f"  H1: at least one prompt mean differs\n\n"
        f"Group statistics:\n{summary.to_string()}\n\n"
        f"ANOVA table:\n{anova.to_string()}\n\n"
        f"Interpretation:\n"
        f"  F = {f_val:.3f}, {sig}, partial eta-squared = {eta2:.3f}\n"
        f"  {interp}\n\n"
        f"Tukey HSD pairwise comparisons:\n{tukey.to_string()}\n"
    )
    (RESULTS / "anova_results.txt").write_text(out_txt)

    # Save rubric for repo link
    (RESULTS / "rubric.txt").write_text(render_rubric_for_reviewer())

    # ── Boxplot ──────────────────────────────────────────────────────────
    order = ["A_minimal", "B_structured", "C_fewshot"]
    data = [df[df["prompt"] == p]["total"].values for p in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 2})
    colors = ["#e74c3c", "#f39c12", "#00d4aa"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    for i, vals in enumerate(data, start=1):
        jitter = np.random.uniform(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals,
                   alpha=0.5, color="black", s=18, zorder=3)
    ax.set_ylabel(f"Total Rubric Score (0–{MAX_SCORE})")
    ax.set_xlabel("Prompt Variant")
    ax.set_title(f"Private Markets Briefing Quality by Reporter Prompt\n"
                 f"One-Way ANOVA F={f_val:.2f}, p={p_val:.4g}")
    ax.set_ylim(0, MAX_SCORE + 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "boxplot.png", dpi=140)
    plt.close()
    print(f"\nWrote hw3_results/boxplot.png")

    # ── Per-dimension heatmap (normalized per column for mixed scales) ──
    dim_means = df.groupby("prompt")[DIMS].mean().reindex(order)
    max_scale = np.array([RUBRIC[d]["max"] for d in DIMS])
    normalized = dim_means.values / max_scale
    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(normalized, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(DIMS)))
    ax.set_xticklabels(DIMS, rotation=30, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    for i in range(len(order)):
        for j in range(len(DIMS)):
            ax.text(j, i, f"{dim_means.values[i, j]:.2f}/{max_scale[j]}",
                    ha="center", va="center", fontsize=10,
                    color="black" if normalized[i, j] > 0.3 else "white")
    ax.set_title("Mean Score per Dimension by Prompt (color = % of max)")
    plt.colorbar(im, ax=ax, label="Fraction of max scale")
    plt.tight_layout()
    plt.savefig(RESULTS / "per_dimension.png", dpi=140)
    plt.close()
    print(f"Wrote hw3_results/per_dimension.png")

    # ── Headline ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("HEADLINE RESULT")
    print("="*60)
    print(f"  F({int(anova.loc[0, 'DF'])}, {int(anova.loc[1, 'DF'])}) = {f_val:.2f}")
    print(f"  p = {p_val:.4g}")
    print(f"  partial eta-squared = {eta2:.3f}")
    print(f"  Means: A={summary.loc['A_minimal','mean']:.2f}, "
          f"B={summary.loc['B_structured','mean']:.2f}, "
          f"C={summary.loc['C_fewshot','mean']:.2f} (out of {MAX_SCORE})")


# ═════════════════════════════════════════════════════════════════════════════
# 9. MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30,
                    help="reports per prompt (default 30, matching the lab)")
    ap.add_argument("--skip-generate", action="store_true",
                    help="reuse hw3_results/reports.json (skip generation)")
    ap.add_argument("--skip-validate", action="store_true",
                    help="reuse hw3_results/scores.csv (skip validation)")
    args = ap.parse_args()

    # Step 1: upstream (cached)
    upstream = run_upstream()

    # Step 2: generate
    reports_path = RESULTS / "reports.json"
    if args.skip_generate and reports_path.exists():
        print(f"\n[skip] reusing {reports_path}")
        reports = json.loads(reports_path.read_text())
    else:
        reports = generate_all(args.n, upstream)

    # Step 3: validate
    scores_path = RESULTS / "scores.csv"
    if args.skip_validate and scores_path.exists():
        print(f"\n[skip] reusing {scores_path}")
        df = pd.read_csv(scores_path)
    else:
        df = validate_all(reports, upstream)

    # Step 4: analyze
    analyze(df)

    print(f"\nAll outputs in {RESULTS.resolve()}/")


if __name__ == "__main__":
    main()
