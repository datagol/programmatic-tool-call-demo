# Programmatic Tool Calling (PTC) Demo

A generic Python implementation of the Programmatic Tool Calling pattern. Instead of relying on a provider-managed sandbox, this demo runs its own local code execution engine — making the pattern portable to any LLM that supports standard tool calling.

## How it works

1. The LLM receives a single `execute_code` tool and a system prompt describing the available functions
2. The LLM writes Python code that calls those functions to gather and process data
3. Our local sandbox executes the code with the tool functions injected into the namespace
4. `stdout` is returned to the LLM as the tool result
5. The LLM summarizes the findings

This is the same pattern as Anthropic's managed PTC — the LLM writes code that orchestrates tool calls, processes results in code, and only the final output reaches the model's context — but without depending on any provider-specific features.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here
```

## Run

```bash
python main.py
```

## Run tests

```bash
pytest test_tools.py test_sandbox.py -v
```

## What to expect

```
User: Query sales data for the West, East, and Central regions, ...

--- API call #1 ---
[Code Execution]
regions = ["West", "East", "Central"]
totals = {}
for region in regions:
    rows = query_database(f"SELECT * FROM sales WHERE region = '{region}'")
    totals[region] = sum(r['revenue'] for r in rows)
...

[stdout]
Highest revenue: West with $571,000
  West: $571,000
  East: $434,000
  Central: $376,000

--- API call #2 ---
Claude: The West region had the highest total revenue at $571,000...

Done.
```

Claude writes one piece of code that queries all three regions, aggregates the results, and prints a summary. Only that summary comes back to Claude's context — not the raw data from each query.

## Files

| File | Purpose |
|------|---------|
| `main.py` | Entry point — agentic loop with standard tool calling |
| `sandbox.py` | Local Python code execution engine |
| `tools.py` | Mock tool implementations (database, weather) |
| `test_sandbox.py` | Sandbox tests |
| `test_tools.py` | Tool tests |
| `requirements.txt` | Dependencies |
| `.env.example` | API key template |
