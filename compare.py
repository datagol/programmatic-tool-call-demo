"""Compare all agent configurations.

Runs four agents:
  1. Regular (no PTC)       — LangChain, direct tool calls
  2. PTC Local (LangChain)  — LangChain, local exec()
  3. PTC Daytona (LangChain)— LangChain, remote Daytona sandbox
  4. PTC Raw (OpenAI API)   — no framework, raw OpenAI-compatible API

Run:
  pip install -r requirements.txt
  export ANTHROPIC_API_KEY=your-key
  export DAYTONA_API_KEY=your-key
  python compare.py
"""

import os
import sys
import time

sys.path.insert(0, "agent-no-ptc")
sys.path.insert(0, "langchain-agent-ptc")
sys.path.insert(0, "openai-raw-agent-ptc")

import regular_agent
import ptc_agent
from ptc_harness import PTCHarness, AgentResult
from mock_api import TOOL_FUNCTIONS, get_employees, get_expenses, get_budget
from metrics import Metrics

PROMPT = (
    "Which engineering department employees exceeded their Q3 travel budget? "
    "For each employee, get their expense records for Q3, sum up only the "
    "travel-category expenses, compare against their budget, and give me a "
    "summary showing each employee's name, travel spend, budget, and whether "
    "they are over or under."
)


def run_raw_ptc(prompt: str) -> Metrics:
    """Run the raw OpenAI-API PTC harness against Anthropic's compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    harness = PTCHarness(tool_functions={
        "get_employees": get_employees,
        "get_expenses":  get_expenses,
        "get_budget":    get_budget,
    })

    result = harness.run(
        query=prompt,
        client=client,
        model="gpt-4.1-mini",
        verbose=True,
    )

    # Convert AgentResult to Metrics for uniform comparison
    m = Metrics("PTC Raw (OpenAI API)")
    m.api_calls = result.api_calls
    m.input_tokens = result.input_tokens
    m.output_tokens = result.output_tokens
    m.elapsed = result.elapsed_sec
    m.final_answer = result.answer
    m.per_call = [
        {"call": i + 1, "input": 0, "output": 0}
        for i in range(result.api_calls)
    ]
    return m


def print_comparison(results: list[Metrics]):
    reg = results[0]

    print("\n" + "═" * 90)
    print("  COMPARISON")
    print("═" * 90)

    headers = [r.label for r in results]
    col_w = max(len(h) for h in headers) + 2
    print(f"\n  {'Metric':<22}", end="")
    for h in headers:
        print(f" {h:>{col_w}}", end="")
    print()
    print(f"  {'─' * 22}", end="")
    for _ in headers:
        print(f" {'─' * col_w}", end="")
    print()

    rows = [
        ("API round-trips", [r.api_calls for r in results]),
        ("Total input tokens", [r.input_tokens for r in results]),
        ("Total output tokens", [r.output_tokens for r in results]),
        ("Total tokens", [r.input_tokens + r.output_tokens for r in results]),
        ("Wall-clock (s)", [round(r.elapsed, 2) for r in results]),
    ]

    for label, vals in rows:
        print(f"  {label:<22}", end="")
        for v in vals:
            if isinstance(v, float):
                print(f" {v:>{col_w}.2f}", end="")
            else:
                print(f" {v:>{col_w},}", end="")
        print()

    # Savings vs regular
    reg_input = reg.input_tokens
    print(f"\n  {'Input token savings':<22}", end="")
    for r in results:
        if r is reg:
            print(f" {'—':>{col_w}}", end="")
        else:
            pct = ((reg_input - r.input_tokens) / reg_input * 100) if reg_input else 0
            print(f" {f'{pct:.0f}%':>{col_w}}", end="")
    print("\n")


def main():
    print(f"Model: {regular_agent.MODEL}")
    print(f"\nPrompt: {PROMPT}\n")

    all_results = []

    print("=" * 60)
    print("1/4  Running regular tool calling (no PTC)...")
    print("=" * 60)
    reg = regular_agent.run(PROMPT)
    reg.print_summary()
    all_results.append(reg)

    print("=" * 60)
    print("2/4  Running PTC Local (LangChain)...")
    print("=" * 60)
    ptc_local = ptc_agent.run(PROMPT, sandbox=False)
    ptc_local.print_summary()
    all_results.append(ptc_local)

    print("=" * 60)
    print("3/4  Running PTC Daytona (LangChain)...")
    print("=" * 60)
    ptc_daytona = ptc_agent.run(PROMPT, sandbox=True)
    ptc_daytona.print_summary()
    all_results.append(ptc_daytona)

    print("=" * 60)
    print("4/4  Running PTC Raw (OpenAI-compatible API)...")
    print("=" * 60)
    ptc_raw = run_raw_ptc(PROMPT)
    ptc_raw.print_summary()
    all_results.append(ptc_raw)

    print_comparison(all_results)

    print("═" * 90)
    print("  FINAL ANSWERS")
    print("═" * 90)
    for r in all_results:
        print(f"\n  [{r.label}]")
        print(f"{r.final_answer}\n")


if __name__ == "__main__":
    main()
