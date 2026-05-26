"""
Predefined persona behavior "matrices".

Each persona is described as a dictionary of feature weights that characterize
a typical user of that type.  These values are used:
  1. As class-center seeds when the PersonaClassifier has little training data.
  2. As labels when generating synthetic training examples in mock_data_generator.py.

Feature keys must match those produced by data_preprocessor.py's
`build_user_feature_vector()` function.

Personas
--------
SOLE_PROPRIETOR     – small business owner, frequent simple payments & invoicing
BUSINESS_PROFESSIONAL – corporate user, complex transactions, reports, analytics
STARTER_CORPORATE   – new company, onboarding flows, basic account management
ACCOUNTANT          – heavy ledger/reporting work, batch operations, read-heavy
"""

from dataclasses import dataclass, field
from typing import Dict

# ──────────────────────────────────────────────────────────────────────────────
# Page/action vocabulary (must be kept in sync with data_preprocessor.py)
# ──────────────────────────────────────────────────────────────────────────────

ALL_PAGES = [
    "dashboard",
    "accounts.overview",
    "accounts.details",
    "payments.overview",
    "payments.new",
    "payments.history",
    "transfers.overview",
    "transfers.new",
    "invoices.overview",
    "invoices.new",
    "reports.overview",
    "reports.cashflow",
    "reports.analytics",
    "onboarding.welcome",
    "onboarding.company",
    "onboarding.accounts",
    "ledger.overview",
    "ledger.entries",
    "batch.overview",
    "batch.upload",
    "settings.profile",
    "settings.notifications",
    "support.overview",
]

ALL_EVENT_TYPES = ["PAGE_VIEW", "CLICK", "ACTION"]

ALL_ACTION_IDS = [
    "button.transfer",
    "button.pay",
    "button.download",
    "button.upload",
    "button.filter",
    "button.approve",
    "button.reject",
    "menu.open",
    "menu.close",
    "form.submit",
    "form.cancel",
    "export.csv",
    "export.pdf",
]


# ──────────────────────────────────────────────────────────────────────────────
# Persona definitions
# Each key is a page ID; value is the *relative visit frequency weight*.
# Values do NOT need to sum to 1 — normalisation is done in the preprocessor.
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PersonaProfile:
    name: str
    label: int                             # integer class index
    page_weights: Dict[str, float]         # page_id → frequency weight
    action_weights: Dict[str, float]       # action_id → frequency weight
    preferred_hours: list                  # peak usage hours (0–23)
    description: str = ""


PERSONAS: Dict[str, PersonaProfile] = {
    "SOLE_PROPRIETOR": PersonaProfile(
        name="SOLE_PROPRIETOR",
        label=0,
        page_weights={
            "dashboard":            0.15,
            "accounts.overview":    0.10,
            "payments.overview":    0.15,
            "payments.new":         0.20,
            "payments.history":     0.10,
            "invoices.overview":    0.10,
            "invoices.new":         0.10,
            "transfers.new":        0.05,
            "settings.profile":     0.05,
        },
        action_weights={
            "button.pay":           0.30,
            "button.transfer":      0.20,
            "form.submit":          0.20,
            "button.filter":        0.10,
            "export.pdf":           0.10,
            "menu.open":            0.10,
        },
        preferred_hours=[9, 10, 11, 14, 15, 16],
        description="Small business owner — frequent simple payments & invoicing"
    ),

    "BUSINESS_PROFESSIONAL": PersonaProfile(
        name="BUSINESS_PROFESSIONAL",
        label=1,
        page_weights={
            "dashboard":            0.08,
            "accounts.overview":    0.08,
            "payments.overview":    0.08,
            "payments.new":         0.10,
            "transfers.overview":   0.08,
            "transfers.new":        0.08,
            "reports.overview":     0.15,
            "reports.cashflow":     0.12,
            "reports.analytics":    0.15,
            "batch.overview":       0.05,
            "batch.upload":         0.03,
        },
        action_weights={
            "button.approve":       0.20,
            "button.filter":        0.15,
            "export.csv":           0.20,
            "export.pdf":           0.15,
            "button.download":      0.15,
            "form.submit":          0.15,
        },
        preferred_hours=[8, 9, 10, 11, 14, 15, 16, 17],
        description="Corporate power user — reports, analytics, complex transactions"
    ),

    "STARTER_CORPORATE": PersonaProfile(
        name="STARTER_CORPORATE",
        label=2,
        page_weights={
            "dashboard":                0.20,
            "onboarding.welcome":       0.15,
            "onboarding.company":       0.15,
            "onboarding.accounts":      0.15,
            "accounts.overview":        0.10,
            "accounts.details":         0.10,
            "payments.overview":        0.08,
            "support.overview":         0.07,
        },
        action_weights={
            "form.submit":          0.30,
            "menu.open":            0.20,
            "button.filter":        0.10,
            "form.cancel":          0.15,
            "menu.close":           0.15,
            "button.upload":        0.10,
        },
        preferred_hours=[10, 11, 14, 15],
        description="New company — onboarding flows, basic account management"
    ),

    "ACCOUNTANT": PersonaProfile(
        name="ACCOUNTANT",
        label=3,
        page_weights={
            "dashboard":            0.05,
            "ledger.overview":      0.20,
            "ledger.entries":       0.20,
            "reports.overview":     0.12,
            "reports.cashflow":     0.12,
            "reports.analytics":    0.10,
            "batch.overview":       0.10,
            "batch.upload":         0.08,
            "payments.history":     0.03,
        },
        action_weights={
            "export.csv":           0.25,
            "export.pdf":           0.20,
            "button.download":      0.15,
            "button.filter":        0.15,
            "button.upload":        0.15,
            "form.submit":          0.10,
        },
        preferred_hours=[8, 9, 10, 16, 17],
        description="Accountant — ledger, reporting, batch operations"
    ),
}

PERSONA_NAMES = list(PERSONAS.keys())    # ["SOLE_PROPRIETOR", "BUSINESS_PROFESSIONAL", ...]
NUM_PERSONAS = len(PERSONAS)             # 4
