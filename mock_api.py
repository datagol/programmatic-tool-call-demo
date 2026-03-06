"""
mock_api.py
===========
Simulates a corporate HR and expense management API.

Provides three functions that mimic real-world third-party APIs:
  - get_employees(department)          → list of employees
  - get_expenses(employee_id, quarter) → verbose list of expense records
  - get_budget(employee_id)            → travel budget for an employee

The expense data is intentionally verbose and noisy (receipt URLs, approval
chains, merchant metadata, etc.) to illustrate the token-consumption problem
that Programmatic Tool Calling (PTC) is designed to solve.
"""

import json
import random

# ---------------------------------------------------------------------------
# Static employee data
# ---------------------------------------------------------------------------

EMPLOYEES = {
    "engineering": [
        {"id": "ENG001", "name": "Alice Chen",   "role": "Senior Software Engineer", "level": "senior"},
        {"id": "ENG002", "name": "Bob Martinez",  "role": "Staff Engineer",           "level": "staff"},
        {"id": "ENG003", "name": "Carol White",   "role": "Software Engineer",        "level": "mid"},
        {"id": "ENG004", "name": "David Kim",     "role": "Principal Engineer",       "level": "principal"},
        {"id": "ENG005", "name": "Emma Johnson",  "role": "Junior Engineer",          "level": "junior"},
        {"id": "ENG006", "name": "Frank Liu",     "role": "Senior Software Engineer", "level": "senior"},
    ],
}

# Travel budget per employee (USD, quarterly)
BUDGETS = {
    "ENG001": 5000,   # standard
    "ENG002": 5000,   # standard
    "ENG003": 7500,   # custom exception
    "ENG004": 10000,  # principal engineer
    "ENG005": 5000,   # standard
    "ENG006": 5000,   # standard
}

# Deterministic Q3 travel totals (some over budget, some under)
TRAVEL_TOTALS_Q3 = {
    "ENG001": 6753.62,  # OVER  ($5,000 limit)
    "ENG002":  210.99,  # under ($5,000 limit)
    "ENG003": 7100.00,  # under ($7,500 custom limit)
    "ENG004": 1122.91,  # under ($10,000 custom limit)
    "ENG005": 4396.28,  # under ($5,000 limit)
    "ENG006": 5289.35,  # OVER  ($5,000 limit)
}

MERCHANTS = [
    "Delta Airlines", "United Airlines", "American Airlines",
    "Marriott Hotels", "Hilton Hotels", "Hyatt Hotels",
    "Uber", "Lyft", "Hertz Car Rental",
    "Starbucks", "Chipotle", "The Capital Grille",
    "AWS re:Invent", "Google Cloud Next", "Salesforce Dreamforce",
]

APPROVAL_CHAIN = [
    {"approver_id": "MGR001", "name": "Sarah Johnson", "approved_at": "2024-09-15T10:00:00Z"},
    {"approver_id": "DIR001", "name": "Michael Lee",   "approved_at": "2024-09-16T14:30:00Z"},
]


def _make_expense(employee_id: str, idx: int, category: str, amount: float) -> dict:
    """Generate a single verbose expense record (deterministic per employee+idx)."""
    rng = random.Random(hash(f"{employee_id}-{idx}"))
    merchant = rng.choice(MERCHANTS)
    return {
        "expense_id":        f"{employee_id}_Q3_{idx:03d}",
        "employee_id":       employee_id,
        "quarter":           "Q3",
        "date":              f"2024-{rng.randint(7, 9):02d}-{rng.randint(1, 28):02d}",
        "category":          category,
        "description":       f"{category.capitalize()} — {merchant}",
        "amount":            round(amount, 2),
        "currency":          "USD",
        "status":            "approved",
        "receipt_url":       f"https://receipts.corp.internal/{employee_id}/Q3/{idx:03d}.pdf",
        "merchant_name":     merchant,
        "merchant_city":     rng.choice(["San Francisco", "New York", "Chicago", "Austin", "Seattle"]),
        "payment_method":    rng.choice(["Corporate Visa", "Corporate Amex", "Personal Reimbursement"]),
        "project_code":      f"PROJ-{rng.randint(1000, 9999)}",
        "cost_center":       f"CC-{rng.randint(100, 999)}",
        "approval_chain":    APPROVAL_CHAIN,
        "notes":             rng.choice(["Q3 planning", "client meeting", "conference", "team offsite"]),
        "tax_amount":        round(amount * 0.08, 2),
        "reimbursable":      True,
        "flagged_for_audit": False,
    }


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------

def get_employees(department: str) -> str:
    """
    Return a JSON list of employees for the given department.

    Parameters
    ----------
    department : str
        Department name, e.g. 'engineering'.

    Returns
    -------
    str
        JSON-encoded list of employee objects.
    """
    dept = department.lower().strip()
    employees = EMPLOYEES.get(dept, [])
    return json.dumps(employees)


def get_expenses(employee_id: str, quarter: str) -> str:
    """
    Return a verbose JSON list of expense line items for an employee.

    Each record contains extensive metadata (receipt URLs, approval chains,
    merchant details, project codes, etc.) to simulate a real-world API
    that returns far more data than is needed for a simple budget check.

    Parameters
    ----------
    employee_id : str
        Employee identifier, e.g. 'ENG001'.
    quarter : str
        Quarter string, e.g. 'Q3'.

    Returns
    -------
    str
        JSON-encoded list of expense objects.
    """
    if quarter.upper() != "Q3":
        return json.dumps([])

    travel_total = TRAVEL_TOTALS_Q3.get(employee_id, 0.0)
    rng = random.Random(hash(employee_id))

    num_travel = rng.randint(5, 10)
    num_other  = rng.randint(8, 15)

    # Distribute travel total across travel records
    travel_amounts: list[float] = []
    remaining = travel_total
    for i in range(num_travel - 1):
        lo = 50.0
        hi = max(lo + 1, remaining - lo * (num_travel - i - 1))
        amt = round(rng.uniform(lo, hi), 2)
        travel_amounts.append(amt)
        remaining -= amt
    travel_amounts.append(round(remaining, 2))

    expenses = []
    idx = 1
    for amt in travel_amounts:
        expenses.append(_make_expense(employee_id, idx, "travel", amt))
        idx += 1

    for _ in range(num_other):
        cat = rng.choice(["meals", "software", "equipment", "office", "conference"])
        amt = round(rng.uniform(20, 500), 2)
        expenses.append(_make_expense(employee_id, idx, cat, amt))
        idx += 1

    rng.shuffle(expenses)
    return json.dumps(expenses)


def get_budget(employee_id: str) -> str:
    """
    Return the quarterly travel budget for an employee.

    Parameters
    ----------
    employee_id : str
        Employee identifier, e.g. 'ENG001'.

    Returns
    -------
    str
        JSON-encoded dict with keys: employee_id, travel_budget, currency,
        has_custom_budget, reason.
    """
    budget = BUDGETS.get(employee_id, 5000)
    is_custom = budget != 5000
    return json.dumps({
        "employee_id":       employee_id,
        "travel_budget":     budget,
        "currency":          "USD",
        "has_custom_budget": is_custom,
        "reason":            "Custom exception for role requirements" if is_custom else "Standard quarterly limit",
    })


# ---------------------------------------------------------------------------
# Tool registry — shared by both agents
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS: dict[str, callable] = {
    "get_employees": get_employees,
    "get_expenses":  get_expenses,
    "get_budget":    get_budget,
}

# JSON Schema definitions for the three tools (OpenAI format)
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_employees",
            "description": (
                "Returns a JSON list of all employees in a given department. "
                "Each object includes id, name, role, and level."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "department": {
                        "type": "string",
                        "description": "Department name, e.g. 'engineering'.",
                    }
                },
                "required": ["department"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_expenses",
            "description": (
                "Returns a verbose JSON list of expense line items for an employee in a given quarter. "
                "Each record includes category, amount, status, merchant metadata, approval chain, "
                "receipt URL, project codes, and more. "
                "IMPORTANT: only records with status='approved' count toward budget limits. "
                "The travel category is the one subject to quarterly budget limits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                        "description": "Employee identifier, e.g. 'ENG001'.",
                    },
                    "quarter": {
                        "type": "string",
                        "description": "Quarter string, e.g. 'Q3'.",
                    },
                },
                "required": ["employee_id", "quarter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_budget",
            "description": (
                "Returns the quarterly travel budget for a specific employee. "
                "Most employees have a standard $5,000 limit, but some have custom exceptions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                        "description": "Employee identifier, e.g. 'ENG001'.",
                    }
                },
                "required": ["employee_id"],
            },
        },
    },
]
