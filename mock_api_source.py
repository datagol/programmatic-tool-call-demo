"""Python source string of mock_api functions for Daytona sandbox injection.

This exact code gets executed inside the remote sandbox so that
get_employees(), get_expenses(), and get_budget() are available as callables.
"""

MOCK_API_SOURCE = '''
import json
import random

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

BUDGETS = {
    "ENG001": 5000,
    "ENG002": 5000,
    "ENG003": 7500,
    "ENG004": 10000,
    "ENG005": 5000,
    "ENG006": 5000,
}

TRAVEL_TOTALS_Q3 = {
    "ENG001": 6753.62,
    "ENG002":  210.99,
    "ENG003": 7100.00,
    "ENG004": 1122.91,
    "ENG005": 4396.28,
    "ENG006": 5289.35,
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


def _make_expense(employee_id, idx, category, amount):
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


def get_employees(department):
    dept = department.lower().strip()
    employees = EMPLOYEES.get(dept, [])
    return json.dumps(employees)


def get_expenses(employee_id, quarter):
    if quarter.upper() != "Q3":
        return json.dumps([])
    travel_total = TRAVEL_TOTALS_Q3.get(employee_id, 0.0)
    rng = random.Random(hash(employee_id))
    num_travel = rng.randint(5, 10)
    num_other  = rng.randint(8, 15)
    travel_amounts = []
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


def get_budget(employee_id):
    budget = BUDGETS.get(employee_id, 5000)
    is_custom = budget != 5000
    return json.dumps({
        "employee_id":       employee_id,
        "travel_budget":     budget,
        "currency":          "USD",
        "has_custom_budget": is_custom,
        "reason":            "Custom exception for role requirements" if is_custom else "Standard quarterly limit",
    })
'''
