"""Regular Tool Calling agent — each tool result flows into the LLM context.

The agent receives get_employees, get_expenses, and get_budget as direct
LangChain tools. Every verbose JSON response (receipt URLs, approval chains,
merchant metadata, etc.) is appended to the conversation history.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.tools import tool

from mock_api import get_employees, get_expenses, get_budget
from metrics import Metrics

MODEL = "claude-sonnet-4-6"


@tool
def get_employees_tool(department: str) -> str:
    """Returns a JSON list of all employees in a given department.
    Each object includes id, name, role, and level."""
    return get_employees(department)


@tool
def get_expenses_tool(employee_id: str, quarter: str) -> str:
    """Returns a verbose JSON list of expense line items for an employee
    in a given quarter. Each record includes category, amount, status,
    merchant metadata, approval chain, receipt URL, project codes, and more.
    IMPORTANT: only records with category='travel' and status='approved'
    count toward quarterly travel budget limits."""
    return get_expenses(employee_id, quarter)


@tool
def get_budget_tool(employee_id: str) -> str:
    """Returns the quarterly travel budget for a specific employee.
    Most employees have a standard $5,000 limit, but some have custom
    exceptions. Returns JSON with travel_budget amount."""
    return get_budget(employee_id)


def run(prompt: str) -> Metrics:
    llm = ChatAnthropic(model=MODEL)
    agent = create_agent(
        llm,
        tools=[get_employees_tool, get_expenses_tool, get_budget_tool],
        system_prompt="You are a helpful HR analytics assistant.",
    )

    start = time.time()
    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    elapsed = time.time() - start

    return Metrics.from_result("Regular Tool Calling", result, elapsed)
