"""
Data preprocessor.

Converts raw behavior event JSON (from the export endpoint or mock generator)
into ML-ready tensors for both models:

  • ShortcutPredictor  → per-user event *sequences*
  • PersonaClassifier  → per-user aggregated *feature vectors*

Typical usage
-------------
    from utils.data_preprocessor import BehaviorPreprocessor

    prep = BehaviorPreprocessor()
    prep.fit(events)                          # build vocabularies

    sequences = prep.build_sequences(events)  # for ShortcutPredictor
    vectors   = prep.build_user_vectors(events)  # for PersonaClassifier
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Vocabulary helpers
# ──────────────────────────────────────────────────────────────────────────────

class Vocab:
    """Maps string tokens to integer indices (0 = <PAD>, 1 = <UNK>)."""

    PAD = 0
    UNK = 1

    def __init__(self):
        self._token2idx: dict[str, int] = {"<PAD>": self.PAD, "<UNK>": self.UNK}
        self._idx2token: list[str] = ["<PAD>", "<UNK>"]

    def fit(self, tokens: list[str]) -> "Vocab":
        for t in tokens:
            if t and t not in self._token2idx:
                idx = len(self._token2idx)
                self._token2idx[t] = idx
                self._idx2token.append(t)
        return self

    def encode(self, token: str | None) -> int:
        if token is None:
            return self.PAD
        return self._token2idx.get(token, self.UNK)

    def decode(self, idx: int) -> str:
        if 0 <= idx < len(self._idx2token):
            return self._idx2token[idx]
        return "<UNK>"

    def __len__(self) -> int:
        return len(self._token2idx)

    def to_dict(self) -> dict:
        return {"token2idx": self._token2idx}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        v = cls()
        for token, idx in d["token2idx"].items():
            if token not in v._token2idx:
                v._token2idx[token] = idx
                while len(v._idx2token) <= idx:
                    v._idx2token.append("<UNK>")
                v._idx2token[idx] = token
        return v


# ──────────────────────────────────────────────────────────────────────────────
# Event sequence container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class UserSequence:
    """A user's event history encoded as parallel integer arrays."""
    user_id: str
    page_ids: list[int]       = field(default_factory=list)
    event_types: list[int]    = field(default_factory=list)
    action_ids: list[int]     = field(default_factory=list)
    days_of_week: list[int]   = field(default_factory=list)   # 1–7
    days_of_month: list[int]  = field(default_factory=list)   # 1–31
    hours: list[int]          = field(default_factory=list)   # 0–23


# ──────────────────────────────────────────────────────────────────────────────
# Main preprocessor
# ──────────────────────────────────────────────────────────────────────────────

class BehaviorPreprocessor:
    """Fits vocabularies on a dataset and converts events to ML features."""

    def __init__(self, sequence_length: int = 20):
        """
        Parameters
        ----------
        sequence_length : int
            Number of past events to keep per prediction step (sliding window).
        """
        self.sequence_length = sequence_length
        self.page_vocab = Vocab()
        self.event_type_vocab = Vocab()
        self.action_vocab = Vocab()
        self._fitted = False

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(self, events: list[dict[str, Any]]) -> "BehaviorPreprocessor":
        """Build vocabularies from a list of raw event dicts."""
        pages = [e.get("pageId") for e in events if e.get("pageId")]
        event_types = [e.get("eventType") for e in events if e.get("eventType")]
        actions = [e.get("actionId") for e in events if e.get("actionId")]

        self.page_vocab.fit(pages)
        self.event_type_vocab.fit(event_types)
        self.action_vocab.fit(actions)
        self._fitted = True
        return self

    # ── Sequence building (for ShortcutPredictor) ──────────────────────────────

    def build_sequences(
        self,
        events: list[dict[str, Any]],
        min_events: int = 5,
    ) -> dict[str, UserSequence]:
        """
        Group events by userId and encode them into integer sequences.
        Events are sorted chronologically per user.

        Returns
        -------
        dict mapping userId → UserSequence
        """
        self._check_fitted()
        user_events: dict[str, list[dict]] = defaultdict(list)
        for e in events:
            uid = e.get("userId")
            if uid:
                user_events[uid].append(e)

        sequences: dict[str, UserSequence] = {}
        for uid, evts in user_events.items():
            if len(evts) < min_events:
                continue
            evts_sorted = sorted(evts, key=lambda x: x.get("occurredAt", ""))
            seq = UserSequence(user_id=uid)
            for e in evts_sorted:
                seq.page_ids.append(self.page_vocab.encode(e.get("pageId")))
                seq.event_types.append(self.event_type_vocab.encode(e.get("eventType")))
                seq.action_ids.append(self.action_vocab.encode(e.get("actionId")))
                seq.days_of_week.append(e.get("dayOfWeek") or 1)
                seq.days_of_month.append(e.get("dayOfMonth") or 1)
                seq.hours.append(e.get("hourOfDay") or 0)
            sequences[uid] = seq

        return sequences

    def make_sliding_windows(
        self,
        sequence: UserSequence,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Produce (X, y) pairs using a sliding window of size `sequence_length`.

        X shape: (num_windows, sequence_length, 6)
            features per step: [page_id, event_type, action_id, day_of_week, day_of_month, hour]
        y shape: (num_windows,)
            next page_id (classification target)
        """
        L = self.sequence_length
        n = len(sequence.page_ids)
        if n <= L:
            return np.empty((0, L, 6), dtype=np.float32), np.empty((0,), dtype=np.int64)

        X_list, y_list = [], []
        for start in range(n - L):
            end = start + L
            window = np.stack([
                sequence.page_ids[start:end],
                sequence.event_types[start:end],
                sequence.action_ids[start:end],
                sequence.days_of_week[start:end],
                sequence.days_of_month[start:end],
                sequence.hours[start:end],
            ], axis=1).astype(np.float32)
            X_list.append(window)
            y_list.append(sequence.page_ids[end])  # predict the NEXT page

        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)

    # ── User feature vectors (for PersonaClassifier) ───────────────────────────

    def build_user_vectors(
        self,
        events: list[dict[str, Any]],
        min_events: int = 10,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Build a fixed-size feature vector per user.

        Features (dimension = |page_vocab| + |action_vocab| + 24 hours + 7 weekdays):
          • Normalised page visit frequencies
          • Normalised action frequencies
          • Normalised hour-of-day distribution
          • Normalised day-of-week distribution

        Returns
        -------
        X : np.ndarray shape (num_users, feature_dim)
        user_ids : list[str] — row order matches X
        """
        self._check_fitted()
        page_size = len(self.page_vocab)
        action_size = len(self.action_vocab)
        feature_dim = page_size + action_size + 24 + 7

        user_events: dict[str, list[dict]] = defaultdict(list)
        for e in events:
            uid = e.get("userId")
            if uid:
                user_events[uid].append(e)

        X_rows, user_ids = [], []
        for uid, evts in user_events.items():
            if len(evts) < min_events:
                continue

            page_counts = np.zeros(page_size, dtype=np.float32)
            action_counts = np.zeros(action_size, dtype=np.float32)
            hour_counts = np.zeros(24, dtype=np.float32)
            dow_counts = np.zeros(7, dtype=np.float32)

            for e in evts:
                page_counts[self.page_vocab.encode(e.get("pageId"))] += 1
                if e.get("actionId"):
                    action_counts[self.action_vocab.encode(e.get("actionId"))] += 1
                hour = e.get("hourOfDay")
                if hour is not None:
                    hour_counts[int(hour) % 24] += 1
                dow = e.get("dayOfWeek")
                if dow is not None:
                    dow_counts[(int(dow) - 1) % 7] += 1

            # Normalise each block independently
            def _norm(arr):
                s = arr.sum()
                return arr / s if s > 0 else arr

            vec = np.concatenate([
                _norm(page_counts),
                _norm(action_counts),
                _norm(hour_counts),
                _norm(dow_counts),
            ])
            X_rows.append(vec)
            user_ids.append(uid)

        return np.array(X_rows, dtype=np.float32), user_ids

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        data = {
            "sequence_length": self.sequence_length,
            "page_vocab": self.page_vocab.to_dict(),
            "event_type_vocab": self.event_type_vocab.to_dict(),
            "action_vocab": self.action_vocab.to_dict(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "BehaviorPreprocessor":
        with open(path) as f:
            data = json.load(f)
        p = cls(sequence_length=data["sequence_length"])
        p.page_vocab = Vocab.from_dict(data["page_vocab"])
        p.event_type_vocab = Vocab.from_dict(data["event_type_vocab"])
        p.action_vocab = Vocab.from_dict(data["action_vocab"])
        p._fitted = True
        return p

    # ── Internal ───────────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call .fit(events) before using the preprocessor.")
