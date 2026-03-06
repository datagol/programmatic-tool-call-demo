"""Programmatic Tool Calling (PTC) agent.

sandbox=False → local exec() with mock API functions injected
sandbox=True  → remote Daytona sandbox with mock API source prepended
"""

import io
import contextlib
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.tools import tool

from mock_api import TOOL_FUNCTIONS
from mock_api_source import MOCK_API_SOURCE
from metrics import Metrics

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """\
You have access to an `execute_code` tool that runs Python code in a sandbox.

The following functions are pre-loaded in the sandbox as regular Python callables:

  get_employees(department: str) -> str
      Returns a JSON-encoded list of employees in the department.
      Each object has keys: id, name, role, level.

  get_expenses(employee_id: str, quarter: str) -> str
      Returns a JSON-encoded list of expense records.
      Each record has keys: category, amount, status, plus other metadata.
      Only records with category='travel' and status='approved' count toward
      quarterly travel budget limits.

  get_budget(employee_id: str) -> str
      Returns a JSON-encoded dict with the employee's quarterly travel budget.
      Keys: employee_id, travel_budget, currency, has_custom_budget, reason.

  json (module): the json standard library module is available.

RULES — follow these strictly:
1. Complete the ENTIRE task in a SINGLE execute_code call. Never split work across
   multiple calls.
2. Your code must parse the JSON responses, extract only what is needed, compute
   the answer, and print a short human-readable summary.
3. NEVER print raw JSON. NEVER print full API responses. Only print computed results
   (names, totals, comparisons). The output should be a few lines, not a data dump.
"""


# ---------------------------------------------------------------------------
# Local execution (exec-based)
# ---------------------------------------------------------------------------

def _local_execute(code: str) -> str:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    namespace = {
        "__builtins__": __builtins__,
        "json": __import__("json"),
    }
    namespace.update(TOOL_FUNCTIONS)

    return_code = 0
    try:
        with contextlib.redirect_stdout(stdout_buf), \
             contextlib.redirect_stderr(stderr_buf):
            exec(code, namespace)
    except Exception:
        stderr_buf.write(traceback.format_exc())
        return_code = 1

    output = stdout_buf.getvalue()
    if return_code != 0:
        output += f"\n[ERROR]\n{stderr_buf.getvalue()}"
    return output


# ---------------------------------------------------------------------------
# Daytona sandbox execution
# ---------------------------------------------------------------------------

def _create_daytona_sandbox():
    from daytona_sdk import Daytona, DaytonaConfig, CreateSandboxFromImageParams, Image

    config = DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"])
    daytona = Daytona(config)

    print("  Creating Daytona sandbox...")
    sandbox = daytona.create(CreateSandboxFromImageParams(
        image=Image.debian_slim("3.12"),
        language="python",
    ))
    print(f"  Sandbox ready: {sandbox.id}")
    return sandbox


def _daytona_execute(code: str, sandbox) -> str:
    full_code = MOCK_API_SOURCE + "\n" + code
    resp = sandbox.process.code_run(full_code)
    if resp.exit_code != 0:
        return f"[stdout]\n{resp.result}\n[exit_code: {resp.exit_code}]"
    return resp.result


# ---------------------------------------------------------------------------
# Public run()
# ---------------------------------------------------------------------------

def run(prompt: str, sandbox: bool = False) -> Metrics:
    daytona_sandbox = _create_daytona_sandbox() if sandbox else None

    @tool
    def execute_code(code: str) -> str:
        """Execute Python code in a sandbox.
        Available functions: get_employees(department), get_expenses(employee_id, quarter),
        get_budget(employee_id), and the json module.
        Use print() to produce output. Write one comprehensive script."""
        if daytona_sandbox is not None:
            return _daytona_execute(code, daytona_sandbox)
        return _local_execute(code)

    llm = ChatAnthropic(model=MODEL)
    agent = create_agent(
        llm,
        tools=[execute_code],
        system_prompt=SYSTEM_PROMPT,
    )

    label = "PTC (Daytona)" if sandbox else "PTC (Local)"

    start = time.time()
    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    elapsed = time.time() - start

    if daytona_sandbox is not None:
        print(f"  Sandbox kept alive: {daytona_sandbox.id}")

    return Metrics.from_result(label, result, elapsed)
