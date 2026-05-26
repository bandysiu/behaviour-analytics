"""
api_reader.py — fetches behavior events from the export endpoint.

Usage
-----
    from utils.api_reader import fetch_events

    events = fetch_events()                      # all events
    events = fetch_events(user_id="user-abc")    # filtered by user
    events = fetch_events(source="data/mock_events.json")  # from local file
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests

# Default endpoint — override via env var BEHAVIOR_EXPORT_URL
DEFAULT_EXPORT_URL = os.getenv(
    "BEHAVIOR_EXPORT_URL",
    "http://localhost:8443/v1/behavior-events/export"
)


def fetch_events(
    user_id: str | None = None,
    source: str | None = None,
    base_url: str = DEFAULT_EXPORT_URL,
    timeout: int = 30,
    verify_ssl: bool = False,
) -> list[dict[str, Any]]:
    """
    Load behavior events either from the live API or a local JSON file.

    Parameters
    ----------
    user_id   : optional filter (API only)
    source    : path to a local JSON file — skips HTTP call when provided
    base_url  : override for the export endpoint
    timeout   : HTTP timeout in seconds
    verify_ssl: set False for local dev (self-signed certs)

    Returns
    -------
    List of event dicts in the format produced by BehaviorEventExportDO.
    """
    if source:
        print(f"Loading events from file: {source}")
        with open(source) as f:
            return json.load(f)

    params = {}
    if user_id:
        params["userId"] = user_id

    print(f"Fetching events from: {base_url} | params={params}")
    response = requests.get(base_url, params=params, timeout=timeout, verify=verify_ssl)
    response.raise_for_status()
    events = response.json()
    print(f"  Received {len(events)} events")
    return events
