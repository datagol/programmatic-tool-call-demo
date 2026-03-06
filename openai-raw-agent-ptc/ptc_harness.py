"""
ptc_harness.py
==============
Generic, LLM-agnostic Programmatic Tool Calling (PTC) harness.

─────────────────────────────────────────────────────────────────────────────
WHAT IS PROGRAMMATIC TOOL CALLING?
─────────────────────────────────────────────────────────────────────────────
In standard tool calling the LLM requests tools one at a time; every raw
result flows back through the model's context window.  For tasks that require
many tool calls (e.g. fetching data for N employees and aggregating it), this
means:
  • N × LLM inference round-trips
  • All raw, verbose API payloads filling the context window
  • High token cost and high latency

Programmatic Tool Calling (PTC) flips this: the LLM writes a complete Python
script that calls tools internally, processes results locally, and prints only
a compact summary. Only that compact output of the script is returned to the
LLM.

This module implements that harness generically, so it works with ANY LLM
that can produce Python code (OpenAI, Anthropic, Gemini, Mistral, Llama, …).

─────────────────────────────────────────────────────────────────────────────
HOW THIS HARNESS WORKS
─────────────────────────────────────────────────────────────────────────────
The harness exposes a single tool to the LLM:

    run_python_script(script: str) -> str

When the LLM calls this tool it submits a Python script as a string.
The harness then:

  1. Injects the registered tool functions into the script's execution
     namespace.  The functions are wrapped to auto-parse their JSON string
     return values into Python objects.
  2. Executes the script in a sandboxed namespace, capturing stdout.
  3. Returns only the printed output to the LLM — not the raw API data.

This way the LLM writes orchestration logic (loops, conditionals, data
filtering, aggregation) in Python rather than asking the host to do it via
multiple round-trips.

─────────────────────────────────────────────────────────────────────────────
USAGE
─────────────────────────────────────────────────────────────────────────────
    from ptc_harness import PTCHarness

    harness = PTCHarness(tool_functions={
        "get_employees": get_employees,
        "get_expenses":  get_expenses,
        "get_budget":    get_budget,
    })

    result = harness.run(
        query  = "Which engineers exceeded their Q3 travel budget?",
        client = openai_client,
        model  = "gpt-4.1-mini",
    )

    print(result.answer)
"""

from __future__ import annotations

import io
import json
import textwrap
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Callable

from openai import OpenAI


# ---------------------------------------------------------------------------
# Result dataclass (shared with standard_agent for easy comparison)
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Holds the outcome and performance metrics of a single agent run."""
    answer:        str
    api_calls:     int
    input_tokens:  int
    output_tokens: int
    elapsed_sec:   float
    messages:      list = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ---------------------------------------------------------------------------
# Script executor
# ---------------------------------------------------------------------------

def _execute_script(script: str, namespace: dict[str, Any]) -> str:
    """
    Execute a Python script string inside a controlled namespace and return
    everything it printed to stdout.

    Parameters
    ----------
    script : str
        The Python script to execute.
    namespace : dict
        The execution namespace (tool functions + stdlib helpers).

    Returns
    -------
    str
        The captured stdout of the script, or an error message.
    """
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(script, namespace)  # noqa: S102
        output = buf.getvalue().strip()
        return output if output else "(script produced no output)"
    except Exception as exc:
        return f"Script execution error: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# PTC Harness
# ---------------------------------------------------------------------------

_PTC_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_python_script",
        "description": (
            "Execute a Python script that calls pre-imported tool functions "
            "to retrieve data, then processes and aggregates the results. "
            "Print a concise final answer to stdout.\n\n"
            "IMPORTANT: tool functions return Python objects (list or dict) "
            "directly — do NOT call json.loads() on their return values.\n\n"
            "Guidelines:\n"
            "  - Call tools as regular Python functions.\n"
            "  - Use loops and data processing to aggregate results BEFORE printing.\n"
            "  - Print only the final, human-readable summary.\n"
            "  - You may call the same tool multiple times (e.g. in a loop)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": (
                        "A complete Python script. Tool functions are already "
                        "available in scope as Python callables that return "
                        "list or dict objects — do not import or redefine them, "
                        "and do not call json.loads() on their results."
                    ),
                }
            },
            "required": ["script"],
        },
    },
}

_SYSTEM_PROMPT_TEMPLATE = textwrap.dedent("""\
    You are a data analyst assistant with access to a corporate API via
    the `run_python_script` tool.

    When given a task that requires fetching and aggregating data:
      1. Write a single Python script that calls the available tool functions
         to retrieve all necessary data.
      2. Process and aggregate the data INSIDE the script.
      3. Print ONLY a concise, human-readable summary — never raw JSON.

    CRITICAL — tool function return types:
      All tool functions return Python objects (list or dict) DIRECTLY.
      Do NOT call json.loads() on their return values.
      Iterate over lists and access dict keys directly.

      Correct usage example:
        employees = get_employees('engineering')   # returns a list of dicts
        for emp in employees:
            expenses = get_expenses(emp['id'], 'Q3')  # returns a list of dicts
            budget   = get_budget(emp['id'])           # returns a dict
            travel_spent = sum(
                e['amount'] for e in expenses
                if e['category'] == 'travel' and e['status'] == 'approved'
            )
            budget_limit = budget['travel_budget']     # key is 'travel_budget'
            if travel_spent > budget_limit:
                print(emp['name'], travel_spent, budget_limit)

    Available tool functions (pre-imported in the script environment):
    {tool_signatures}

    Always use `run_python_script` for data retrieval tasks.
    After receiving the script output, synthesise a clear final answer.
""")


class PTCHarness:
    """
    Generic Programmatic Tool Calling harness.

    Works with any LLM that supports the OpenAI chat-completions API
    (OpenAI, Azure OpenAI, Anthropic via proxy, Gemini, Mistral, …).

    Parameters
    ----------
    tool_functions : dict[str, Callable]
        Mapping of function name → callable.  These functions are injected
        into the script execution namespace and listed in the system prompt.
    """

    def __init__(self, tool_functions: dict[str, Callable]) -> None:
        self._tools = tool_functions
        self._tool_schema = _PTC_TOOL_SCHEMA
        self._system_prompt = self._build_system_prompt()

    # ── Prompt builder ────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """Build the system prompt with tool signatures filled in."""
        sigs = "\n    ".join(
            f"• {name}(…) — {fn.__doc__.strip().splitlines()[0] if fn.__doc__ else ''}"
            for name, fn in self._tools.items()
        )
        return _SYSTEM_PROMPT_TEMPLATE.format(tool_signatures=sigs)

    # ── Script execution namespace ────────────────────────────────────────

    def _make_namespace(self) -> dict[str, Any]:
        """
        Build the execution namespace for user scripts.

        Includes:
          • All registered tool functions, wrapped so they auto-parse JSON
            strings into Python objects (list/dict).  This means the LLM's
            generated script can iterate over results directly without
            needing to call json.loads() manually.
          • json, math, and other commonly needed stdlib modules.
        """
        import json as _json
        import math as _math

        def _wrap(fn: Callable) -> Callable:
            """Wrap a tool function to auto-parse its JSON string return value."""
            def wrapper(*args, **kwargs):
                result = fn(*args, **kwargs)
                if isinstance(result, str):
                    try:
                        return _json.loads(result)
                    except (_json.JSONDecodeError, ValueError):
                        return result
                return result
            wrapper.__name__ = fn.__name__
            wrapper.__doc__  = fn.__doc__
            return wrapper

        ns: dict[str, Any] = {
            "__builtins__": __builtins__,
            "json":         _json,
            "math":         _math,
        }
        # Inject auto-parsing wrappers for all registered tools
        for name, fn in self._tools.items():
            ns[name] = _wrap(fn)
        return ns

    # ── Main entry point ──────────────────────────────────────────────────

    def run(
        self,
        query:   str,
        client:  OpenAI,
        model:   str,
        verbose: bool = True,
    ) -> AgentResult:
        """
        Run the PTC agent loop for a single query.

        The LLM is given the `run_python_script` tool.  When it calls the
        tool, the harness executes the script, captures stdout, and returns
        only that compact output to the LLM.  The raw, verbose tool payloads
        never enter the LLM's context window.

        Parameters
        ----------
        query : str
            The user's natural-language question.
        client : OpenAI
            An OpenAI-compatible client instance.
        model : str
            The model identifier to use.
        verbose : bool
            Whether to print step-by-step progress.

        Returns
        -------
        AgentResult
            The final answer and performance metrics.
        """
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": query},
        ]

        api_calls     = 0
        input_tokens  = 0
        output_tokens = 0
        start         = time.perf_counter()
        namespace     = self._make_namespace()

        if verbose:
            print(f"\n{'─'*60}")
            print(f"[PTC Agent] Query: {query}")
            print(f"{'─'*60}")

        while True:
            # ── LLM call ──────────────────────────────────────────────────
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=[self._tool_schema],
            )

            api_calls     += 1
            input_tokens  += response.usage.prompt_tokens
            output_tokens += response.usage.completion_tokens

            msg = response.choices[0].message

            if verbose:
                print(f"\n[API call #{api_calls}] stop_reason={response.choices[0].finish_reason} "
                      f"| tokens in={response.usage.prompt_tokens} "
                      f"out={response.usage.completion_tokens}")

            # ── No tool calls → final answer ───────────────────────────────
            if not msg.tool_calls:
                elapsed = time.perf_counter() - start
                if verbose:
                    print(f"\n[PTC Agent] Final answer received.")
                return AgentResult(
                    answer=msg.content or "",
                    api_calls=api_calls,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    elapsed_sec=elapsed,
                    messages=messages,
                )

            # ── Execute the run_python_script tool call ────────────────────
            messages.append(msg)

            tool_results = []
            for tc in msg.tool_calls:
                if tc.function.name != "run_python_script":
                    tool_results.append({
                        "role":         "tool",
                        "tool_call_id": tc.id,
                        "content":      f"Unknown tool: {tc.function.name}",
                    })
                    continue

                args   = json.loads(tc.function.arguments)
                script = args.get("script", "")

                if verbose:
                    lines = script.splitlines()
                    print(f"\n  → run_python_script called ({len(lines)} lines):")
                    for i, line in enumerate(lines, 1):
                        print(f"     {i:3d} │ {line}")

                # ── CORE PTC STEP: execute script, capture only stdout ────
                script_output = _execute_script(script, namespace)

                if verbose:
                    print(f"\n  ← script output ({len(script_output)} chars):")
                    for line in script_output.splitlines():
                        print(f"       {line}")

                # Only the compact script output enters the LLM context
                tool_results.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      script_output,   # ← compact, not raw JSON
                })

            messages.extend(tool_results)
