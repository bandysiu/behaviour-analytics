#!/usr/bin/env python3
"""
run_persona_classifier.py
=========================
Manual POC runner for the PersonaClassifier MLP.

Workflow
--------
1. Load events (from local file or live API)
2. Fit preprocessor (build vocabularies)
3. Build per-user aggregated feature vectors
4. Build labelled training set using persona-seeded synthetic data
5. Train the MLP classifier
6. Predict personas for all users in the dataset
7. Print a summary table and optional cluster analysis

Usage examples
--------------
# Train on seeded synthetic data only (no real events needed)
python run_persona_classifier.py --seed-only

# Train seed data + real events from file (real events are unlabelled → unsupervised mix)
python run_persona_classifier.py --source data/mock_events.json

# Load a saved model and predict on new events
python run_persona_classifier.py --source data/mock_events.json --load saved_models/persona.pt --no-train

# Predict only for a specific user
python run_persona_classifier.py --source data/mock_events.json --user-id user-abc123
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from utils.api_reader import fetch_events
from utils.data_preprocessor import BehaviorPreprocessor
from models.persona_classifier import PersonaClassifier, build_seeded_dataset, train_persona_classifier
from personas.persona_matrices import PERSONA_NAMES


# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run PersonaClassifier POC")
    parser.add_argument("--source",        type=str,  default=None,  help="Path to local events JSON")
    parser.add_argument("--user-id",       type=str,  default=None,  help="Show prediction only for this user")
    parser.add_argument("--seed-only",     action="store_true",      help="Train only on seeded synthetic data (no real events)")
    parser.add_argument("--epochs",        type=int,  default=30,    help="Training epochs")
    parser.add_argument("--seed-samples",  type=int,  default=300,   help="Synthetic samples per persona")
    parser.add_argument("--save",          type=str,  default="saved_models/persona.pt", help="Path to save model")
    parser.add_argument("--load",          type=str,  default=None,  help="Path to load model checkpoint")
    parser.add_argument("--no-train",      action="store_true",      help="Skip training (requires --load)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load events (may be empty if --seed-only)
    events = []
    if not args.seed_only:
        if args.source:
            events = fetch_events(source=args.source)
        else:
            try:
                events = fetch_events()
            except Exception as e:
                print(f"Could not reach API ({e}). Use --source or --seed-only.")
                sys.exit(1)
        print(f"Loaded {len(events)} events")

    # 2. Fit preprocessor
    prep_path = "saved_models/preprocessor_persona.json"
    if args.load and os.path.exists(prep_path):
        prep = BehaviorPreprocessor.load(prep_path)
        print(f"Preprocessor loaded ← {prep_path}")
    else:
        prep = BehaviorPreprocessor()
        prep.fit(events) if events else prep.fit([])
        # Always fit vocabularies with the full known page/action sets
        # so the feature vectors are consistent
        from personas.persona_matrices import ALL_PAGES, ALL_ACTION_IDS, ALL_EVENT_TYPES
        prep.page_vocab.fit(ALL_PAGES)
        prep.event_type_vocab.fit(ALL_EVENT_TYPES)
        prep.action_vocab.fit(ALL_ACTION_IDS)
        os.makedirs("saved_models", exist_ok=True)
        prep.save(prep_path)
        print(f"Preprocessor saved → {prep_path}")

    page_size = len(prep.page_vocab)
    action_size = len(prep.action_vocab)
    feature_dim = page_size + action_size + 24 + 7
    print(f"Feature dimension: {feature_dim}")

    # 3. Build model
    model = PersonaClassifier(
        input_dim=feature_dim,
        hidden_dim=256,
        num_personas=len(PERSONA_NAMES),
    )

    if args.load and os.path.exists(args.load):
        print(f"Loading model from {args.load}")
        model.load_state_dict(torch.load(args.load, map_location=device))
    elif args.no_train:
        sys.exit("--no-train requires a valid --load path")
    else:
        # 4. Build training data
        print(f"\nBuilding seeded training set ({args.seed_samples} samples/persona)...")
        X_seed, y_seed = build_seeded_dataset(
            page_vocab=prep.page_vocab,
            action_vocab=prep.action_vocab,
            samples_per_persona=args.seed_samples,
        )
        print(f"Seeded dataset: {X_seed.shape[0]} samples × {X_seed.shape[1]} features")
        print(f"Label distribution: {Counter(y_seed.tolist())}")

        X_train_np, y_train_np = X_seed, y_seed

        # 5. Train
        split = int(0.85 * len(X_train_np))
        idx = np.random.permutation(len(X_train_np))
        X_tr = torch.from_numpy(X_train_np[idx[:split]])
        y_tr = torch.from_numpy(y_train_np[idx[:split]])
        X_val = torch.from_numpy(X_train_np[idx[split:]])
        y_val = torch.from_numpy(y_train_np[idx[split:]])

        print(f"\nTraining: {len(X_tr)} | Validation: {len(X_val)}")
        train_persona_classifier(
            model, X_tr, y_tr, X_val, y_val,
            epochs=args.epochs,
            device=device,
        )
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        torch.save(model.state_dict(), args.save)
        print(f"\nModel saved → {args.save}")

    # 6. Predict on real events (if available)
    if not events:
        print("\nNo real events loaded. Use --source to load events for prediction.")
        return

    X_users, user_ids = prep.build_user_vectors(events)
    if len(user_ids) == 0:
        print("No users with enough events for prediction.")
        return

    X_tensor = torch.from_numpy(X_users)
    predictions = model.predict_persona(X_tensor)

    # 7. Print results
    print("\n" + "=" * 70)
    print("PERSONA PREDICTIONS")
    print("=" * 70)

    target_users = [args.user_id] if args.user_id else None
    persona_counts: Counter = Counter()

    for uid, pred in zip(user_ids, predictions):
        if target_users and uid not in target_users:
            continue
        persona_counts[pred["persona"]] += 1

        if target_users or len(user_ids) <= 20:
            bar = "█" * int(pred["confidence"] * 30)
            print(f"\nUser: {uid}")
            print(f"  Persona    : {pred['persona']}")
            print(f"  Confidence : {pred['confidence']:.1%}  {bar}")
            print(f"  All scores : ", end="")
            for name, p in pred["probabilities"].items():
                print(f"{name}={p:.2f}", end="  ")
            print()

    # Summary
    print("\n" + "=" * 70)
    print("PERSONA DISTRIBUTION SUMMARY")
    print("=" * 70)
    total = sum(persona_counts.values())
    for persona, count in sorted(persona_counts.items(), key=lambda x: -x[1]):
        pct = count / total if total else 0
        bar = "█" * int(pct * 40)
        print(f"  {persona:<30} {count:4d} users  ({pct:.1%})  {bar}")

    print(f"\nTotal users predicted: {total}")


if __name__ == "__main__":
    main()
