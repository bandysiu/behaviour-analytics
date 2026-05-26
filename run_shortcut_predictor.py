#!/usr/bin/env python3
"""
run_shortcut_predictor.py
=========================
Manual POC runner for the ShortcutPredictor LSTM model.

Workflow
--------
1. Load events (from local file or live API export endpoint)
2. Fit preprocessor (build page / action vocabularies)
3. Build per-user sliding-window sequences
4. Train the LSTM (or load a saved checkpoint)
5. Predict top-5 shortcuts for each user
6. Optionally display day-specific predictions (payday vs normal day)

Usage examples
--------------
# Train on mock data and print predictions
python run_shortcut_predictor.py --source data/mock_events.json

# Fetch live data from the export endpoint and train
python run_shortcut_predictor.py

# Load a previously saved model and only predict (no training)
python run_shortcut_predictor.py --source data/mock_events.json --load saved_models/shortcut.pt --no-train

# Predict only for a specific user
python run_shortcut_predictor.py --source data/mock_events.json --user-id user-abc123

# Show day-specific shortcuts (payday = day 15 of month)
python run_shortcut_predictor.py --source data/mock_events.json --demo-day 15
"""

import argparse
import os
import sys

import numpy as np
import torch

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from utils.api_reader import fetch_events
from utils.data_preprocessor import BehaviorPreprocessor
from models.shortcut_predictor import ShortcutPredictor, train_shortcut_predictor


# ──────────────────────────────────────────────────────────────────────────────

def build_training_tensors(preprocessor, sequences):
    """Collect all sliding windows from all users into a single dataset."""
    X_all, y_all = [], []
    for seq in sequences.values():
        X_user, y_user = preprocessor.make_sliding_windows(seq)
        if X_user.shape[0] > 0:
            X_all.append(X_user)
            y_all.append(y_user)

    if not X_all:
        raise ValueError("No training windows found. Ensure users have enough events (>sequence_length).")

    X = torch.from_numpy(np.concatenate(X_all, axis=0))
    y = torch.from_numpy(np.concatenate(y_all, axis=0))
    return X, y


def predict_for_user(model, preprocessor, sequence, k=5, override_day=None):
    """
    Predict top-K shortcuts for a single user.

    override_day: if set (1–31), replaces day_of_month in the last window
    to simulate a payday or specific date.
    """
    X_user, _ = preprocessor.make_sliding_windows(sequence)
    if X_user.shape[0] == 0:
        return None

    # Use the most recent window
    x_last = torch.from_numpy(X_user[-1:])   # (1, seq_len, 6)

    if override_day is not None:
        x_last = x_last.clone()
        x_last[0, :, 4] = float(override_day)   # day_of_month feature

    shortcuts = model.predict_top_k(x_last, preprocessor.page_vocab, k=k)
    return shortcuts[0]


def main():
    parser = argparse.ArgumentParser(description="Run ShortcutPredictor POC")
    parser.add_argument("--source",    type=str,  default=None,  help="Path to local events JSON (skip HTTP if set)")
    parser.add_argument("--user-id",   type=str,  default=None,  help="Show predictions only for this user")
    parser.add_argument("--top-k",     type=int,  default=5,     help="Number of shortcuts to predict")
    parser.add_argument("--epochs",    type=int,  default=15,    help="Training epochs")
    parser.add_argument("--embed-dim", type=int,  default=32,    help="Embedding dimension")
    parser.add_argument("--hidden",    type=int,  default=128,   help="LSTM hidden size")
    parser.add_argument("--save",      type=str,  default="saved_models/shortcut.pt", help="Path to save model")
    parser.add_argument("--load",      type=str,  default=None,  help="Path to load model checkpoint")
    parser.add_argument("--no-train",  action="store_true",      help="Skip training (requires --load)")
    parser.add_argument("--demo-day",  type=int,  default=None,  help="Simulate this day-of-month for predictions")
    parser.add_argument("--seq-len",   type=int,  default=20,    help="Sequence window length")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load events
    events = fetch_events(source=args.source)
    print(f"Loaded {len(events)} events")

    # 2. Fit preprocessor
    prep_path = "saved_models/preprocessor_shortcut.json"
    if args.load and os.path.exists(prep_path):
        print(f"Loading preprocessor from {prep_path}")
        prep = BehaviorPreprocessor.load(prep_path)
    else:
        from personas.persona_matrices import ALL_PAGES, ALL_ACTION_IDS, ALL_EVENT_TYPES
        prep = BehaviorPreprocessor(sequence_length=args.seq_len)
        prep.fit(events)
        # Ensure full known vocabulary is included for stable model dimensions
        prep.page_vocab.fit(ALL_PAGES)
        prep.event_type_vocab.fit(ALL_EVENT_TYPES)
        prep.action_vocab.fit(ALL_ACTION_IDS)
        os.makedirs("saved_models", exist_ok=True)
        prep.save(prep_path)
        print(f"Preprocessor saved → {prep_path}")

    print(f"Vocabulary sizes — pages: {len(prep.page_vocab)}, "
          f"event_types: {len(prep.event_type_vocab)}, "
          f"actions: {len(prep.action_vocab)}")

    # 3. Build sequences
    sequences = prep.build_sequences(events)
    print(f"Users with enough events: {len(sequences)}")

    # 4. Build or load model
    model = ShortcutPredictor(
        page_vocab_size=len(prep.page_vocab),
        event_type_vocab_size=len(prep.event_type_vocab),
        action_vocab_size=len(prep.action_vocab),
        embed_dim=args.embed_dim,
        lstm_hidden=args.hidden,
    )

    if args.load and os.path.exists(args.load):
        print(f"Loading model weights from {args.load}")
        model.load_state_dict(torch.load(args.load, map_location=device))
    elif args.no_train:
        sys.exit("--no-train requires a valid --load path")
    else:
        # 5. Train
        print("\nBuilding training tensors...")
        X, y = build_training_tensors(prep, sequences)
        print(f"Dataset: {X.shape[0]} windows, {X.shape[1]} steps, {X.shape[2]} features")

        split = int(0.9 * len(X))
        idx = torch.randperm(len(X))
        X_train, y_train = X[idx[:split]], y[idx[:split]]
        X_val,   y_val   = X[idx[split:]], y[idx[split:]]

        print(f"\nTraining: {len(X_train)} samples | Validation: {len(X_val)} samples")
        train_shortcut_predictor(
            model, X_train, y_train, X_val, y_val,
            epochs=args.epochs,
            device=device,
        )
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        torch.save(model.state_dict(), args.save)
        print(f"\nModel saved → {args.save}")

    # 6. Predict
    print("\n" + "=" * 60)
    print(f"TOP-{args.top_k} SHORTCUT PREDICTIONS")
    if args.demo_day:
        print(f"  (Simulating day-of-month = {args.demo_day})")
    print("=" * 60)

    target_users = [args.user_id] if args.user_id else list(sequences.keys())[:10]

    for uid in target_users:
        if uid not in sequences:
            print(f"\nUser {uid}: not found or insufficient events")
            continue

        shortcuts = predict_for_user(
            model, prep, sequences[uid],
            k=args.top_k,
            override_day=args.demo_day,
        )
        if shortcuts is None:
            continue

        print(f"\nUser: {uid}")
        for rank, (page, prob) in enumerate(shortcuts, start=1):
            bar = "█" * int(prob * 40)
            print(f"  {rank}. {page:<35} {prob:.1%}  {bar}")

    if args.demo_day:
        print(f"\n  ^ Predictions above are for day {args.demo_day} of the month.")
        normal_day = 10
        print(f"\n  Comparison — same users, day {normal_day} (normal day):")
        for uid in target_users[:3]:
            if uid not in sequences:
                continue
            shortcuts_normal = predict_for_user(
                model, prep, sequences[uid],
                k=args.top_k,
                override_day=normal_day,
            )
            if shortcuts_normal is None:
                continue
            print(f"\n  User: {uid}  (day {normal_day})")
            for rank, (page, prob) in enumerate(shortcuts_normal, start=1):
                print(f"    {rank}. {page:<35} {prob:.1%}")


if __name__ == "__main__":
    main()
