"""
Mock data generator.

Generates a realistic synthetic dataset of front-end behavioral events,
mimicking what `GET /v1/behavior-events/export` would return.

Usage
-----
    python data/mock_data_generator.py
    python data/mock_data_generator.py --users 200 --events-per-user 300 --out data/mock_events.json

Output
------
A JSON file (default: data/mock_events.json) in exactly the same format
as the export endpoint, ready to be fed into the preprocessor.
"""

import argparse
import json
import random
import sys
import os
import uuid
from datetime import datetime, timedelta

# Allow running from any directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from personas.persona_matrices import PERSONAS, PERSONA_NAMES, ALL_PAGES, ALL_ACTION_IDS, ALL_EVENT_TYPES


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _weighted_choice(weights: dict) -> str:
    keys = list(weights.keys())
    probs = list(weights.values())
    total = sum(probs)
    probs = [p / total for p in probs]
    return random.choices(keys, weights=probs, k=1)[0]


def _payday_boost(day_of_month: int, page_id: str) -> float:
    """
    On paydays (day 1, 15, last day ~28-31) boost payment/transfer pages.
    Returns a multiplier for visit probability.
    """
    is_payday = day_of_month in {1, 15, 28, 29, 30, 31}
    payment_pages = {"payments.new", "payments.overview", "transfers.new", "invoices.new"}
    if is_payday and page_id in payment_pages:
        return 3.0
    return 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Event generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_session(
    user_id: str,
    persona_name: str,
    session_date: datetime,
    min_events: int = 3,
    max_events: int = 15,
) -> list[dict]:
    """Generate a single session (sequence of events) for one user."""
    persona = PERSONAS[persona_name]
    session_id = f"sess-{uuid.uuid4().hex[:12]}"
    events = []

    # Always start on dashboard
    current_page = "dashboard"
    num_events = random.randint(min_events, max_events)

    for i in range(num_events):
        event_time = session_date + timedelta(seconds=i * random.randint(10, 120))
        day_of_month = event_time.day

        # Decide event type
        event_type = random.choices(
            ALL_EVENT_TYPES,
            weights=[0.50, 0.30, 0.20],
            k=1
        )[0]

        # Decide page (with payday boost)
        if event_type in ("PAGE_VIEW", "CLICK"):
            raw_weights = {
                page: persona.page_weights.get(page, 0.01) * _payday_boost(day_of_month, page)
                for page in ALL_PAGES
            }
            current_page = _weighted_choice(raw_weights)
            action_id = None
        else:  # ACTION
            action_id = _weighted_choice(persona.action_weights)

        events.append({
            "id": str(uuid.uuid4()),
            "userId": user_id,
            "sessionId": session_id,
            "eventType": event_type,
            "pageId": current_page,
            "actionId": action_id,
            "metadata": None,
            "occurredAt": event_time.isoformat(),
            "dayOfWeek": event_time.isoweekday(),       # 1=Mon
            "dayOfMonth": event_time.day,
            "monthOfYear": event_time.month,
            "hourOfDay": event_time.hour,
            "experienceTier": "CORPORATE" if persona_name != "SOLE_PROPRIETOR" else "PRIVATE",
        })

    return events


def generate_dataset(
    num_users: int = 100,
    events_per_user: int = 200,
    days_back: int = 90,
    seed: int = 42,
) -> list[dict]:
    random.seed(seed)
    all_events: list[dict] = []

    for u in range(num_users):
        user_id = f"user-{uuid.uuid4().hex[:8]}"
        persona_name = random.choice(PERSONA_NAMES)

        # Distribute sessions over `days_back` days
        events_generated = 0
        while events_generated < events_per_user:
            day_offset = random.randint(0, days_back)
            session_date = datetime.now() - timedelta(days=day_offset)
            # Bias toward persona preferred hours
            pref_hour = random.choice(PERSONAS[persona_name].preferred_hours)
            session_date = session_date.replace(
                hour=pref_hour,
                minute=random.randint(0, 59),
                second=0,
                microsecond=0,
            )
            session_events = generate_session(
                user_id=user_id,
                persona_name=persona_name,
                session_date=session_date,
            )
            all_events.extend(session_events)
            events_generated += len(session_events)

    # Sort chronologically
    all_events.sort(key=lambda e: e["occurredAt"])
    return all_events


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate mock behavior event data")
    parser.add_argument("--users", type=int, default=100, help="Number of synthetic users")
    parser.add_argument("--events-per-user", type=int, default=200, help="Approx events per user")
    parser.add_argument("--days-back", type=int, default=90, help="Days of history to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--out", type=str, default="data/mock_events.json", help="Output JSON file path")
    args = parser.parse_args()

    print(f"Generating mock data: {args.users} users, ~{args.events_per_user} events/user, {args.days_back} days history...")
    dataset = generate_dataset(
        num_users=args.users,
        events_per_user=args.events_per_user,
        days_back=args.days_back,
        seed=args.seed,
    )

    with open(args.out, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"✓ Generated {len(dataset)} events → {args.out}")
    print(f"  Persona distribution preview (first 20 users):")
    seen_users = {}
    for evt in dataset:
        uid = evt["userId"]
        if uid not in seen_users:
            seen_users[uid] = evt["experienceTier"]
        if len(seen_users) >= 20:
            break
    from collections import Counter
    tier_counts = Counter(seen_users.values())
    for tier, count in tier_counts.items():
        print(f"    {tier}: {count}")


if __name__ == "__main__":
    main()
