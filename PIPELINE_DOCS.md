# Behavior Analytics Pipeline — Developer Documentation

> **Status:** POC / Active Development  
> **Owner:** `exp-channel-personalization`  
> **Python module:** `behavior-analytics/`

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Backend — Java (exp-channel-personalization)](#2-backend--java-exp-channel-personalization)
   - [Database](#21-database)
   - [API Endpoints](#22-api-endpoints)
   - [Request Format & How to Extend It](#23-request-format--how-to-extend-it)
   - [Running the Backend](#24-running-the-backend)
3. [ML Module — Python (behavior-analytics)](#3-ml-module--python-behavior-analytics)
   - [Setup](#31-setup)
   - [Project Structure](#32-project-structure)
   - [Step 1 — Generate or Load Data](#33-step-1--generate-or-load-data)
   - [Step 2 — Train ShortcutPredictor](#34-step-2--train-shortcutpredictor)
   - [Step 3 — Train PersonaClassifier](#35-step-3--train-personaclassifier)
   - [Step 4 — Run Predictions](#36-step-4--run-predictions)
4. [Personas](#4-personas)
   - [Defined Personas](#41-defined-personas)
   - [Adding or Editing a Persona](#42-adding-or-editing-a-persona)
5. [Data Glossary](#5-data-glossary)
6. [How to Extend the System](#6-how-to-extend-the-system)
   - [Adding a New Page ID](#61-adding-a-new-page-id)
   - [Adding a New Action ID](#62-adding-a-new-action-id)
   - [Adding Extra Fields to the JSON Request](#63-adding-extra-fields-to-the-json-request)
   - [Promoting an Extra Field to a First-Class Column](#64-promoting-an-extra-field-to-a-first-class-column)
7. [Database — Inspection & Maintenance](#7-database--inspection--maintenance)
8. [Troubleshooting](#8-troubleshooting)
9. [Roadmap](#9-roadmap)

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────┐
│          Internet Banking Front-end      │
│  (clicks, page visits, actions)          │
└────────────────┬────────────────────────┘
                 │  POST /v1/behavior-events
                 │  Header: SB-User-Auth-Customer-Id
                 ▼
┌─────────────────────────────────────────┐
│      exp-channel-personalization         │
│      (Spring Boot, Java)                 │
│                                          │
│  BehaviorEventController                 │
│  BehaviorEventService                    │
│  BehaviorEventRepository                 │
│                                          │
│  ┌─────────────────────────────────┐    │
│  │  H2 File Database               │    │
│  │  ~/.behavior-analytics/         │    │
│  │  behavior-db  (persistent)      │    │
│  └─────────────────────────────────┘    │
│                                          │
│  GET /v1/behavior-events/export ─────────┼──┐
└─────────────────────────────────────────┘  │
                                              │ JSON
                 ┌────────────────────────────┘
                 ▼
┌─────────────────────────────────────────┐
│      behavior-analytics/  (Python)       │
│                                          │
│  run_shortcut_predictor.py               │
│    → LSTM model                          │
│    → Top-5 shortcuts per user            │
│    → Day-aware (payday detection)        │
│                                          │
│  run_persona_classifier.py               │
│    → MLP model                           │
│    → Persona assignment per user         │
│    → Cluster users for feature rollouts  │
└─────────────────────────────────────────┘
```

**Key design decisions:**
- The H2 database lives in `~/.behavior-analytics/` — it survives service restarts and does **not** share anything with `core-channel-personalization`.
- The JSON request body is intentionally flexible: any unknown fields are stored in the `metadata` column as raw JSON, so the front-end schema can evolve without touching the backend.
- Models are **run manually** for this POC. No background job. No API inference endpoint yet.

---

## 2. Backend — Java (`exp-channel-personalization`)

### 2.1 Database

| Property | Value |
|---|---|
| Engine | H2 (file mode) |
| File location | `~/.behavior-analytics/behavior-db.mv.db` |
| Flyway migration | `src/main/resources/db/behavior/V1__create_behavior_events_table.sql` |
| H2 Console URL | `http://localhost:8080/h2-console` (dev only, management port) |

**Table: `behavior_events`**

| Column | Type | Description |
|---|---|---|
| `id` | VARCHAR(36) | UUID, primary key |
| `user_id` | VARCHAR(255) | Authenticated customer ID from the `SB-User-Auth-Customer-Id` header |
| `session_id` | VARCHAR(255) | Front-end session identifier (optional) |
| `event_type` | VARCHAR(100) | `PAGE_VIEW` · `CLICK` · `ACTION` |
| `page_id` | VARCHAR(255) | Logical page/route (e.g. `payments.overview`) |
| `action_id` | VARCHAR(255) | Specific action within a page (e.g. `button.transfer`) |
| `metadata` | CLOB | Raw JSON — all unknown fields from the request body land here |
| `occurred_at` | TIMESTAMP | Client-side timestamp, or server time if omitted |
| `day_of_week` | SMALLINT | 1 = Monday … 7 = Sunday (derived from `occurred_at`) |
| `day_of_month` | SMALLINT | 1–31 |
| `month_of_year` | SMALLINT | 1–12 |
| `hour_of_day` | SMALLINT | 0–23 |
| `experience_tier` | VARCHAR(50) | `PRIVATE` · `CORPORATE` · etc. |
| `created_at` | TIMESTAMP | Server-side insert time |

---

### 2.2 API Endpoints

#### `POST /v1/behavior-events` — Ingest an event

Stores a single behavioral event from the front-end.

**Required header:**
```
SB-User-Auth-Customer-Id: <customer-id>
```

**Minimal request body:**
```json
{
  "eventType": "PAGE_VIEW",
  "pageId": "payments.overview"
}
```

**Full request body:**
```json
{
  "eventType": "PAGE_VIEW",
  "pageId": "payments.overview",
  "actionId": "button.transfer",
  "sessionId": "sess-abc123",
  "experienceTier": "PRIVATE",
  "occurredAt": "2024-05-15T09:23:00"
}
```

**Response `201 Created`:**
```json
{
  "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "userId": "customer-001",
  "pageId": "payments.overview",
  "eventType": "PAGE_VIEW",
  "occurredAt": "2024-05-15T09:23:00"
}
```

---

#### `GET /v1/behavior-events/export` — Export for ML

Returns all stored events as JSON, ready for the Python ML pipeline.

| Query param | Required | Description |
|---|---|---|
| `userId` | No | If set, returns only events for that user |

**Examples:**
```bash
# Export all events
GET /v1/behavior-events/export

# Export for one user
GET /v1/behavior-events/export?userId=customer-001
```

**Response `200 OK`:** array of full event objects (see `BehaviorEventExportDO`).

---

### 2.3 Request Format & How to Extend It

The request body is **open schema by design**. Here is the exact mapping logic:

```
JSON field         → mapped to
─────────────────────────────────────────────────────
eventType          → behavior_events.event_type
pageId             → behavior_events.page_id
actionId           → behavior_events.action_id
sessionId          → behavior_events.session_id
occurredAt         → behavior_events.occurred_at  (ISO-8601, optional — defaults to server time)
experienceTier     → behavior_events.experience_tier

ANY OTHER FIELD    → serialized and stored in behavior_events.metadata (CLOB)
                     e.g. { "scrollDepth": 80, "referrer": "dashboard" }
```

**Adding extra fields from the front-end requires zero backend changes.** Just send them:

```json
{
  "eventType": "CLICK",
  "pageId": "payments.new",
  "sessionId": "sess-xyz",
  "scrollDepth": 80,
  "referrerPage": "dashboard",
  "deviceType": "DESKTOP",
  "abTestVariant": "B"
}
```

The extra fields (`scrollDepth`, `referrerPage`, `deviceType`, `abTestVariant`) are automatically stored in `metadata` as:
```json
{"scrollDepth":80,"referrerPage":"dashboard","deviceType":"DESKTOP","abTestVariant":"B"}
```

> **To promote a field to its own database column** (for better queryability / ML features), see [Section 6.4](#64-promoting-an-extra-field-to-a-first-class-column).

---

### 2.4 Running the Backend

The backend runs as part of the normal `exp-channel-personalization` Spring Boot application.

```bash
cd exp-channel-personalization

# Build
./gradlew build

# Run locally
./gradlew bootRun

# The H2 database is automatically created at:
#   ~/.behavior-analytics/behavior-db.mv.db
# on first startup (Flyway migration runs automatically).
```

**Verify the endpoint is up:**
```bash
curl -k -X POST https://localhost:8443/v1/behavior-events \
  -H "Content-Type: application/json" \
  -H "SB-User-Auth-Customer-Id: test-user-001" \
  -d '{"eventType":"PAGE_VIEW","pageId":"dashboard"}'
```

**Open H2 Console** (management port, dev only):
```
URL:      http://localhost:8080/h2-console
JDBC URL: jdbc:h2:file:~/.behavior-analytics/behavior-db
User:     behavior
Password: behavior
```

---

## 3. ML Module — Python (`behavior-analytics/`)

### 3.1 Setup

> **Prerequisite:** Python 3.9+

```bash
cd behavior-analytics

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**

| Package | Purpose |
|---|---|
| `torch` | Neural network models (LSTM, MLP) |
| `numpy` | Array operations |
| `pandas` | Data inspection / exploration |
| `scikit-learn` | Train/test split, metrics |
| `requests` | Fetch data from the export endpoint |
| `matplotlib` / `seaborn` | Visualisation (optional) |
| `tqdm` | Progress bars |

---

### 3.2 Project Structure

```
behavior-analytics/
│
├── run_shortcut_predictor.py   ← Entry point: train & predict top-5 shortcuts
├── run_persona_classifier.py   ← Entry point: train & predict user personas
│
├── data/
│   └── mock_data_generator.py  ← Generate synthetic events for testing
│
├── models/
│   ├── shortcut_predictor.py   ← LSTM model class + training loop
│   └── persona_classifier.py   ← MLP model class + seeded dataset builder
│
├── utils/
│   ├── data_preprocessor.py    ← Vocabulary building, feature engineering
│   └── api_reader.py           ← Load events from file or live API
│
├── personas/
│   └── persona_matrices.py     ← Persona definitions (page weights, action weights)
│
├── saved_models/               ← Trained .pt checkpoints + preprocessor JSON (git-ignored)
├── data/mock_events.json       ← Generated mock data (git-ignored)
└── requirements.txt
```

---

### 3.3 Step 1 — Generate or Load Data

#### Option A — Mock data (no backend needed)

```bash
# Generate 200 synthetic users, ~300 events each, 90 days of history
python data/mock_data_generator.py \
  --users 200 \
  --events-per-user 300 \
  --days-back 90 \
  --out data/mock_events.json

# Quick small dataset for rapid testing
python data/mock_data_generator.py --users 20 --events-per-user 50
```

| Flag | Default | Description |
|---|---|---|
| `--users` | 100 | Number of synthetic users |
| `--events-per-user` | 200 | Approximate events per user |
| `--days-back` | 90 | Days of history to generate |
| `--seed` | 42 | Random seed (for reproducibility) |
| `--out` | `data/mock_events.json` | Output file path |

#### Option B — Live data from the backend

```bash
# Set the export URL (or leave default: http://localhost:8443/v1/behavior-events/export)
export BEHAVIOR_EXPORT_URL=https://your-dev-env:8443/v1/behavior-events/export

# Save to file for offline ML runs
python -c "
from utils.api_reader import fetch_events
import json
events = fetch_events()
json.dump(events, open('data/real_events.json', 'w'), indent=2)
print(f'Saved {len(events)} events')
"
```

---

### 3.4 Step 2 — Train ShortcutPredictor

The **ShortcutPredictor** is an LSTM that looks at a user's last `N` events (sequence window) and predicts the top-5 pages they are most likely to visit next. It is day-aware: `day_of_week` and `day_of_month` are features, allowing the model to learn payday behaviour patterns.

#### Train and predict

```bash
python run_shortcut_predictor.py --source data/mock_events.json
```

#### All flags

| Flag | Default | Description |
|---|---|---|
| `--source` | *(HTTP fetch)* | Path to local JSON file. Skips HTTP when set |
| `--epochs` | 15 | Number of training epochs |
| `--top-k` | 5 | Number of shortcuts to predict |
| `--seq-len` | 20 | Sliding window length (events in context) |
| `--embed-dim` | 32 | Embedding vector size per categorical feature |
| `--hidden` | 128 | LSTM hidden state size |
| `--save` | `saved_models/shortcut.pt` | Where to save the trained model |
| `--load` | *(none)* | Load weights from this path instead of training |
| `--no-train` | false | Skip training (requires `--load`) |
| `--user-id` | *(all)* | Show predictions for this user only |
| `--demo-day` | *(none)* | Simulate this day-of-month (e.g. `15` for payday) |

#### Examples

```bash
# Train with more epochs for better accuracy
python run_shortcut_predictor.py --source data/mock_events.json --epochs 50

# Simulate payday (day 15) — compare shortcuts vs normal day
python run_shortcut_predictor.py \
  --source data/mock_events.json \
  --demo-day 15

# Load saved model, predict for one specific user only
python run_shortcut_predictor.py \
  --source data/mock_events.json \
  --load saved_models/shortcut.pt \
  --no-train \
  --user-id customer-001

# Tune the model — longer context window, bigger LSTM
python run_shortcut_predictor.py \
  --source data/mock_events.json \
  --seq-len 30 \
  --embed-dim 64 \
  --hidden 256 \
  --epochs 30
```

#### Saved files after training

| File | Description |
|---|---|
| `saved_models/shortcut.pt` | PyTorch model weights |
| `saved_models/preprocessor_shortcut.json` | Vocabulary mappings (required when loading the model) |

---

### 3.5 Step 3 — Train PersonaClassifier

The **PersonaClassifier** is a multi-layer perceptron (MLP) that takes an aggregated per-user feature vector (page visit frequencies, action frequencies, time-of-day patterns) and assigns one of four personas.

Because there is no labelled real data yet, training uses **seeded synthetic data** generated from the persona matrices in `personas/persona_matrices.py`.

#### Train on seeded data only (no real events needed)

```bash
python run_persona_classifier.py --seed-only
```

#### Train on seeded data + real/mock events (for prediction)

```bash
python run_persona_classifier.py --source data/mock_events.json
```

#### All flags

| Flag | Default | Description |
|---|---|---|
| `--source` | *(HTTP fetch)* | Path to local JSON events file |
| `--seed-only` | false | Train purely on synthetic persona data (no real events needed) |
| `--seed-samples` | 300 | Synthetic training samples per persona |
| `--epochs` | 30 | Training epochs |
| `--save` | `saved_models/persona.pt` | Where to save the trained model |
| `--load` | *(none)* | Load weights from this path |
| `--no-train` | false | Skip training (requires `--load`) |
| `--user-id` | *(all)* | Show prediction for this user only |

#### Examples

```bash
# Train with more synthetic samples for a stronger baseline
python run_persona_classifier.py --seed-only --seed-samples 1000 --epochs 50

# Predict personas for all users in real data
python run_persona_classifier.py \
  --source data/real_events.json \
  --load saved_models/persona.pt \
  --no-train

# Show detailed prediction for one user
python run_persona_classifier.py \
  --source data/mock_events.json \
  --user-id customer-001
```

#### Saved files after training

| File | Description |
|---|---|
| `saved_models/persona.pt` | PyTorch model weights |
| `saved_models/preprocessor_persona.json` | Vocabulary mappings |

---

### 3.6 Step 4 — Run Predictions

Once models are trained, reuse the saved checkpoints with `--no-train`:

```bash
# Shortcuts (skip training, use saved model)
python run_shortcut_predictor.py \
  --source data/mock_events.json \
  --load saved_models/shortcut.pt \
  --no-train

# Personas (skip training, use saved model)
python run_persona_classifier.py \
  --source data/mock_events.json \
  --load saved_models/persona.pt \
  --no-train
```

> **Note:** The `saved_models/preprocessor_*.json` file must exist alongside the `.pt` file. Both are created during training. If you delete one, retrain the model.

---

## 4. Personas

### 4.1 Defined Personas

| ID | Label | Description |
|---|---|---|
| `SOLE_PROPRIETOR` | 0 | Small business owner — frequent simple payments, invoicing, transfers |
| `BUSINESS_PROFESSIONAL` | 1 | Corporate power user — reports, analytics, complex transactions, approvals |
| `STARTER_CORPORATE` | 2 | New company — onboarding flows, basic account management, support-heavy |
| `ACCOUNTANT` | 3 | Ledger/reporting focus — batch operations, CSV exports, read-heavy |

### 4.2 Adding or Editing a Persona

All persona definitions live in **`personas/persona_matrices.py`**.

#### Edit an existing persona

Find the `PersonaProfile` entry and adjust the `page_weights` or `action_weights` dictionaries. Keys are page/action IDs; values are **relative frequency weights** (do not need to sum to 1 — they are normalised internally).

```python
"SOLE_PROPRIETOR": PersonaProfile(
    name="SOLE_PROPRIETOR",
    label=0,
    page_weights={
        "payments.new":  0.25,   # ← increase to make payments more dominant
        "invoices.new":  0.15,
        # ...
    },
    preferred_hours=[9, 10, 11, 14, 15, 16],  # ← peak usage hours
    # ...
)
```

#### Add a new persona

1. Add a new `PersonaProfile` entry to the `PERSONAS` dict in `persona_matrices.py`.
2. Assign the next available `label` integer (e.g. `4`).
3. Update `NUM_PERSONAS` if it becomes stale (it is derived automatically from `len(PERSONAS)`).
4. **Retrain** the `PersonaClassifier` — the `input_dim` and `num_personas` are fixed at train time.

```python
"FAMILY_MANAGER": PersonaProfile(
    name="FAMILY_MANAGER",
    label=4,
    page_weights={
        "accounts.overview":  0.20,
        "payments.new":       0.20,
        "transfers.new":      0.20,
        "settings.profile":   0.10,
    },
    action_weights={
        "button.pay":     0.30,
        "button.transfer": 0.30,
        "form.submit":    0.20,
    },
    preferred_hours=[8, 12, 19, 20, 21],
    description="Private banking family account manager"
)
```

---

## 5. Data Glossary

| Term | Meaning |
|---|---|
| **event** | A single front-end interaction stored as one row in `behavior_events` |
| **pageId** | A dot-notation logical page identifier, e.g. `payments.overview`, `reports.cashflow` |
| **actionId** | A specific user action on a page, e.g. `button.transfer`, `export.csv` |
| **eventType** | Category of event: `PAGE_VIEW`, `CLICK`, or `ACTION` |
| **sequence** | A time-ordered list of a user's events used by the ShortcutPredictor |
| **feature vector** | A fixed-size numerical summary of a user's behaviour used by the PersonaClassifier |
| **sliding window** | A fixed-length sub-sequence used as a single training example (default: 20 events) |
| **payday** | Day-of-month value known to drive specific behaviour (e.g. 1, 15, 28–31) |
| **persona** | A behavioural archetype assigned by the PersonaClassifier |
| **seeded training** | Training using synthetic data generated from persona matrices, before real labelled data is available |

---

## 6. How to Extend the System

### 6.1 Adding a New Page ID

1. Add the page ID string to `ALL_PAGES` in `personas/persona_matrices.py`:
   ```python
   ALL_PAGES = [
       ...,
       "investments.portfolio",   # ← new page
   ]
   ```
2. Optionally add it to relevant persona `page_weights` dicts.
3. **Retrain both models** so the new page is included in the vocabulary.

---

### 6.2 Adding a New Action ID

Same as pages — add to `ALL_ACTION_IDS` in `personas/persona_matrices.py`, update relevant persona `action_weights`, then retrain.

---

### 6.3 Adding Extra Fields to the JSON Request

**No backend change needed.** Just send the new field from the front-end:

```json
{
  "eventType": "CLICK",
  "pageId": "payments.new",
  "myNewField": "someValue"
}
```

`myNewField` is automatically captured in the `metadata` column as JSON. To use it in ML:

1. Read it from `metadata` in the preprocessor:
   ```python
   import json
   metadata = json.loads(event.get("metadata") or "{}")
   my_value = metadata.get("myNewField")
   ```
2. Incorporate it as a feature in `data_preprocessor.py`.

---

### 6.4 Promoting an Extra Field to a First-Class Column

When a previously dynamic field matures and you want it as a proper DB column (for indexing, querying, and direct ML features):

**Step 1 — Add a Flyway migration**

Create `src/main/resources/db/behavior/V2__add_<field>_column.sql`:
```sql
ALTER TABLE behavior_events ADD COLUMN scroll_depth SMALLINT;
```

**Step 2 — Add the field to `BehaviorEvent.java`**
```java
@Column(name = "scroll_depth")
private Short scrollDepth;
```

**Step 3 — Map it in `BehaviorEventRequestDO.java`**

Add an explicit `@JsonProperty` field alongside the existing ones:
```java
@JsonProperty("scrollDepth")
private Short scrollDepth;
```

**Step 4 — Set it in `BehaviorEventService.java`**

Inside the `BehaviorEvent.builder()` block:
```java
.scrollDepth(request.getScrollDepth())
```

Remove the field from the `extraFields` map if it was previously stored there (it will be absent from `metadata` going forward).

**Step 5 — Add to `BehaviorEventExportDO.java`** so the ML pipeline receives it:
```java
@JsonProperty("scrollDepth") Short scrollDepth,
```

**Step 6 — Use in `data_preprocessor.py`**

Add it as a new feature in `make_sliding_windows()` or `build_user_vectors()`.

---

## 7. Database — Inspection & Maintenance

### View data via H2 Console

While the backend is running:
```
Browser: http://localhost:8080/h2-console
JDBC URL: jdbc:h2:file:~/.behavior-analytics/behavior-db
Username: behavior
Password: behavior
```

### Useful SQL queries

```sql
-- Count events by type
SELECT event_type, COUNT(*) FROM behavior_events GROUP BY event_type;

-- Top 10 most visited pages
SELECT page_id, COUNT(*) AS visits
FROM behavior_events
WHERE event_type = 'PAGE_VIEW'
GROUP BY page_id
ORDER BY visits DESC
LIMIT 10;

-- Events for a specific user, chronologically
SELECT * FROM behavior_events
WHERE user_id = 'customer-001'
ORDER BY occurred_at;

-- Payday activity (day 1 or 15)
SELECT page_id, COUNT(*) AS hits
FROM behavior_events
WHERE day_of_month IN (1, 15)
GROUP BY page_id
ORDER BY hits DESC;

-- Events from the last 7 days
SELECT * FROM behavior_events
WHERE occurred_at >= DATEADD('DAY', -7, CURRENT_TIMESTAMP);
```

### Reset / wipe the database

```bash
# Stop the service first, then:
rm ~/.behavior-analytics/behavior-db.mv.db
rm ~/.behavior-analytics/behavior-db.trace.db  # if present

# Next startup will re-run Flyway and create a fresh empty database
```

---

## 8. Troubleshooting

### Backend won't start — datasource error

**Symptom:** `Cannot connect to database` or `HikariPool init failed`  
**Fix:** Check that the `~/.behavior-analytics/` directory is writable:
```bash
mkdir -p ~/.behavior-analytics
```

### `FlywayException: Found non-empty schema` on startup

This happens when a manual schema change was made without going through Flyway.  
**Fix:** Set `spring.flyway.baseline-on-migrate=true` (already set by default) or wipe the DB (see above).

### Python: `ModuleNotFoundError: No module named 'personas'`

Always run Python scripts from the **`behavior-analytics/` directory**:
```bash
cd behavior-analytics
python run_shortcut_predictor.py ...   # ✓ correct
python behavior-analytics/run_...py   # ✗ wrong — module paths break
```

### Python: `RuntimeError: size mismatch` when loading model

The model was trained with a different vocabulary size than the current preprocessor.  
**Fix:** Delete old checkpoints and retrain:
```bash
rm saved_models/*.pt saved_models/preprocessor_*.json
python run_shortcut_predictor.py --source data/mock_events.json
```

### Python: `urllib3 NotOpenSSLWarning` on macOS

This is a harmless warning about LibreSSL vs OpenSSL. It does not affect functionality.

### SSL error fetching from local backend

The dev backend uses a self-signed certificate. The `api_reader.py` already sets `verify_ssl=False` by default. If you still get errors, pass your CA bundle:
```python
from utils.api_reader import fetch_events
events = fetch_events(verify_ssl="/path/to/ca-bundle.crt")
```

---

## 9. Roadmap

| Priority | Item |
|---|---|
| 🔴 High | Collect real front-end events (integrate `POST /v1/behavior-events` in IB front-end) |
| 🔴 High | Manual persona labelling of a sample of users to validate model accuracy |
| 🟡 Medium | Add `scrollDepth`, `timeOnPage`, `referrerPage` as first-class columns for richer ML features |
| 🟡 Medium | Expose shortcut predictions as a REST endpoint (e.g. `GET /v1/shortcuts?userId=…`) |
| 🟡 Medium | Weekly batch retraining job (e.g. Spring `@Scheduled` + Python subprocess) |
| 🟢 Low | Persona assignment written back to user profile (enable feature-flag clustering) |
| 🟢 Low | Hyperparameter tuning grid search (embed_dim, lstm_hidden, dropout, seq_len) |
| 🟢 Low | Replace H2 with PostgreSQL when moving to production |
| 🟢 Low | Evaluate Transformer-based architecture vs LSTM for ShortcutPredictor |
