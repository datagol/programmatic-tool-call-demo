# Programmatic Tool Calling (PTC) — Comparison Demo

A demo that compares **regular tool calling** vs **Programmatic Tool Calling (PTC)** across multiple agent configurations. PTC has the LLM write a Python script that calls tools internally and prints a compact summary — only that summary enters the context window, drastically reducing token usage.

## The Problem

In standard tool calling, the LLM requests tools one at a time. Every raw, verbose API response (receipt URLs, approval chains, merchant metadata, etc.) flows back into the context window. For tasks requiring many tool calls this means:

- **N × LLM round-trips** (high latency)
- **All raw payloads in context** (high token cost)

## The PTC Solution

The LLM writes a single Python script that:
1. Calls all necessary tools in a loop
2. Filters and aggregates the data locally
3. Prints only a concise summary

Only the printed summary is returned to the LLM — not the raw data.

## Project Structure

```
ptc/
├── compare.py                          # Entry point — runs all 4 agents and prints comparison
├── mock_api.py                         # Simulated corporate HR/expense API (verbose responses)
├── mock_api_source.py                  # Source string of mock API for Daytona sandbox injection
├── metrics.py                          # Token/latency metrics collection
├── requirements.txt                    # Top-level dependency (anthropic SDK)
├── agent-no-ptc/
│   ├── regular_agent.py                # LangChain agent with direct tool calls (baseline)
│   └── requirements.txt
├── langchain-agent-ptc/
│   ├── ptc_agent.py                    # LangChain PTC agent (local exec or Daytona sandbox)
│   └── requirements.txt
└── openai-raw-agent-ptc/
    └── ptc_harness.py                  # Framework-free PTC harness using OpenAI-compatible API
```

## Agents Compared

| # | Agent | Framework | How tools run | Description |
|---|-------|-----------|---------------|-------------|
| 1 | **Regular (no PTC)** | LangChain | Direct tool calls | Baseline — every verbose API response enters the LLM context |
| 2 | **PTC Local** | LangChain | Local `exec()` | LLM writes Python; executed locally with mock APIs injected |
| 3 | **PTC Daytona** | LangChain | Remote Daytona sandbox | Same as above but code runs in a remote Daytona sandbox |
| 4 | **PTC Raw (OpenAI API)** | None (raw API) | Local `exec()` | Framework-free harness using OpenAI-compatible chat completions |

## Prerequisites

- Python 3.12+
- API keys for the services you want to test

## Setup

### 1. Install dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# LangChain agents (regular + PTC local/Daytona)
pip install -r langchain-agent-ptc/requirements.txt

# OpenAI raw agent (agent 4)
pip install openai
```

### 2. Set environment variables

```bash
# Required for agents 1–3 (LangChain + Anthropic)
export ANTHROPIC_API_KEY=your-anthropic-key

# Required for agent 4 (OpenAI raw PTC)
export OPENAI_API_KEY=your-openai-key

# Required only for agent 3 (Daytona sandbox)
export DAYTONA_API_KEY=your-daytona-key
```

## Running

### Run the full comparison (all 4 agents)

```bash
python compare.py
```

This runs all four agents against the same prompt, prints per-agent metrics, and shows a side-by-side comparison table of API round-trips, token usage, and wall-clock time.

### Run individual agents

```python
# Regular agent (no PTC)
from agent_no_ptc.regular_agent import run
result = run("Your prompt here")
result.print_summary()

# PTC agent — local execution
from langchain_agent_ptc.ptc_agent import run
result = run("Your prompt here", sandbox=False)
result.print_summary()

# PTC agent — Daytona sandbox
from langchain_agent_ptc.ptc_agent import run
result = run("Your prompt here", sandbox=True)
result.print_summary()
```

## Default Test Prompt

The comparison runs this prompt:

> *"Which engineering department employees exceeded their Q3 travel budget? For each employee, get their expense records for Q3, sum up only the travel-category expenses, compare against their budget, and give me a summary showing each employee's name, travel spend, budget, and whether they are over or under."*

This exercises 6 employees × 3 API calls each = 18 tool invocations, making the token savings from PTC clearly visible.

## Expected Output

The comparison table will show something like:

```
══════════════════════════════════════════════════════════════════════════════════════════
  COMPARISON
══════════════════════════════════════════════════════════════════════════════════════════

  Metric                 Regular Tool Calling   PTC (Local)   PTC (Daytona)   PTC Raw (OpenAI API)
  ──────────────────────────────────────────────────────────────────────────────────────
  API round-trips                          14             2               2                      2
  Total input tokens                  95,000        12,000          12,000                 11,000
  ...

  Input token savings        —           87%           87%                88%
```

PTC agents typically achieve **~85–90% input token reduction** and complete in **2 API round-trips** vs 10+ for the regular agent.

## How It Works Under the Hood

### Regular Agent (baseline)
```
User → LLM → get_employees() → LLM → get_expenses(ENG001) → LLM → get_budget(ENG001) → LLM → ...
                                       ↑ verbose JSON in context for every call
```

### PTC Agent
```
User → LLM → execute_code("""
    employees = get_employees('engineering')
    for emp in employees:
        expenses = get_expenses(emp['id'], 'Q3')
        budget = get_budget(emp['id'])
        travel = sum(e['amount'] for e in expenses if e['category'] == 'travel')
        print(f"{emp['name']}: ${travel:.2f} / ${budget['travel_budget']}")
""") → LLM → final summary
       ↑ only the printed summary enters context
```

## Mock API

The mock API (`mock_api.py`) simulates a corporate HR system with intentionally verbose responses. Each expense record includes 15+ fields (receipt URLs, approval chains, merchant metadata, project codes, etc.) to demonstrate the token-consumption problem PTC solves.

## Model

All LangChain agents use `claude-sonnet-4-6` by default. The raw OpenAI agent uses `gpt-4.1-mini`. You can change these in `regular_agent.py`, `ptc_agent.py`, and `compare.py`.
