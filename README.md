# behavior-analytics

POC for neural-network-based personalization of internet banking shortcuts and customer persona classification.

## What this does

| Model | Input | Output |
|---|---|---|
| **ShortcutPredictor** | User's last N page/click events (sequence) | Top-5 predicted pages (shortcuts) |
| **PersonaClassifier** | Aggregated user behavior vector | Persona: `SOLE_PROPRIETOR` / `BUSINESS_PROFESSIONAL` / `STARTER_CORPORATE` / `ACCOUNTANT` |

Both models are day-aware — the ShortcutPredictor encodes `day_of_week` and `day_of_month` as features, so it can learn that a user always visits `payments.new` on payday (day 1/15/30).

---

## Setup

```bash
cd behavior-analytics
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Data pipeline

### Option A — Generate mock data (no backend needed)

```bash
python data/mock_data_generator.py --users 200 --events-per-user 300 --out data/mock_events.json
```

### Option B — Fetch real data from exp-channel-personalization

```bash
# Make sure the service is running locally or in dev
export BEHAVIOR_EXPORT_URL=https://localhost:8443/v1/behavior-events/export
python -c "from utils.api_reader import fetch_events; import json; json.dump(fetch_events(), open('data/events.json','w'))"
```

---

## Running the models

### ShortcutPredictor

```bash
# Train on mock data and show top-5 shortcuts for first 10 users
python run_shortcut_predictor.py --source data/mock_events.json

# Simulate payday (day 15) — see if predictions change
python run_shortcut_predictor.py --source data/mock_events.json --demo-day 15

# Show shortcuts for a specific user
python run_shortcut_predictor.py --source data/mock_events.json --user-id user-abc123

# Load a saved model (no re-training)
python run_shortcut_predictor.py --source data/mock_events.json --load saved_models/shortcut.pt --no-train
```

### PersonaClassifier

```bash
# Train on seeded synthetic data only (no real events needed)
python run_persona_classifier.py --seed-only

# Train + predict on real/mock events
python run_persona_classifier.py --source data/mock_events.json

# Load saved model and predict
python run_persona_classifier.py --source data/mock_events.json --load saved_models/persona.pt --no-train
```

---

## Project structure

```
behavior-analytics/
├── requirements.txt
├── run_shortcut_predictor.py    ← main POC script for shortcuts
├── run_persona_classifier.py    ← main POC script for personas
├── data/
│   └── mock_data_generator.py  ← generates synthetic events
├── models/
│   ├── shortcut_predictor.py   ← LSTM model + training loop
│   └── persona_classifier.py   ← MLP model + seeded dataset builder
├── utils/
│   ├── data_preprocessor.py    ← vocabulary + feature engineering
│   └── api_reader.py           ← fetch events from API or file
├── personas/
│   └── persona_matrices.py     ← persona definitions & page weights
└── saved_models/               ← .pt checkpoints (git-ignored)
```

---

## Backend endpoint

Events are collected via **exp-channel-personalization**:

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/behavior-events` | Ingest a front-end event (requires `SB-User-Auth-Customer-Id` header) |
| `GET`  | `/v1/behavior-events/export` | Export all events as JSON (optional `?userId=` filter) |
| `GET`  | `/h2-console` | H2 database browser (dev only) |

Data is stored in an H2 file-based database at `~/.behavior-analytics/behavior-db` — persists across service restarts.

### Example ingest payload

```json
{
  "eventType": "PAGE_VIEW",
  "pageId": "payments.overview",
  "sessionId": "sess-abc123",
  "experienceTier": "PRIVATE",
  "occurredAt": "2024-05-15T09:23:00"
}
```

Any extra fields in the JSON are stored in the `metadata` column for forward-compatibility.

---

## Roadmap / TODO

- [ ] Add real training data (collect from production → label via crowdsourcing or manual review)
- [ ] Hyperparameter tuning (embed_dim, lstm_hidden, dropout)
- [ ] Add `day_of_month` payday signal evaluation (A/B test shortcut accuracy on payday vs normal)
- [ ] Expose model inference as a REST endpoint in exp-channel-personalization
- [ ] Periodic retraining job (weekly cron)
- [ ] Persona assignment stored back to user profile for feature flagging
