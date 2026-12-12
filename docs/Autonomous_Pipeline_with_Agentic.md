# Autonomous Flood Pipeline with Agentic Orchestrator

**End-to-end integration guide: `littlelife-ml` + `littlelifego` + `littlelife-agenticOrchestrator`**

This guide explains how the ML forecasting pipeline, the Go backend, and the Python agentic orchestrator actually connect.

The short version:

> **ML forecasts. Go stores and acts. The orchestrator watches the shared database, scores districts, and signals Go. Go then raises the citizen alert, notifies staff, and creates the formal escalation. The orchestrator never writes the citizen alert itself.**

They do **not** call each other directly:

- `littlelife-ml` calls only the Go API.
- `littlelife-agenticOrchestrator` reads the shared Postgres/PostGIS database and calls only the Go API.
- `littlelifego` owns the database schema and all alert delivery.
- There is no direct HTTP call from ML to the orchestrator, or from the orchestrator to ML.

---

## 1. The three runtimes

| Runtime | Language | Main job | What it writes |
|---|---|---|---|
| `littlelife-ml` | Python | Build weekly flood features, run the ResNet-34 + ConvLSTM + U-Net model, turn masks into polygons, upload them | Only its local files and the Go ingestion API |
| `littlelifego` | Go + Postgres/PostGIS | Validate and store predictions, create hazard zones, raise alerts, deliver them, manage escalations and aid | All operational tables: predictions, zones, alerts, deliveries, escalations, aid requests |
| `littlelife-agenticOrchestrator` | Python / FastAPI | Watch fresh AI zones and verified reports, score districts, maintain a state machine, send `escalate` / `stand_down` signals, run citizen chat and optional voice | Its own four tables plus, in the chat/voice path, direct `aid_requests` writes that are a known inconsistency |

Supporting services:

| Service | Role |
|---|---|
| Google Earth Engine | Builds the weekly 11-band composites |
| Kaggle | Training compute and dataset staging |
| Gemini | Citizen chat function calling; falls back to simulation when no key |
| Twilio | Optional outbound voice IVR |
| React web admin | Operator dashboards, map, alerts, monitoring |
| Expo mobile app | Citizen alerts, map, chat, check-in |

For the ML model internals, see:

```text
littlelife-ml/docs/LittleLife_ML_End_to_End_Guide.md
```

This document is about **how the ML output becomes a citizen-facing autonomous action**.

---

## 2. The integration contract

### 2.1 The shared database

The orchestrator and Go API use the same Postgres 17 + PostGIS database.

Key tables:

| Table | Owner | Used by the integration |
|---|---|---|
| `flood_predictions` | Go | One row per ML tile; carries `confidence_score`, `model_version`, `valid_from`, `valid_until` |
| `hazard_zones` | Go | One row per ML tile; polygon boundary, `risk_level`, `source='ai_prediction'`, `status='active'` |
| `regions` | Go | District boundaries; the orchestrator scores districts |
| `incident_reports` | Go | Verified/in-progress flooding reports; the 40% "ground truth" half of the orchestrator score |
| `shelters` | Go | Open shelters and capacity; telemetry only, not part of the risk score |
| `alerts` | Go | Citizen/staff alerts |
| `alert_deliveries` | Go | Per-person delivery rows |
| `escalations` | Go | Formal human follow-up |
| `aid_requests` | Go | Aid tickets |
| `orchestrator_decision_runs` | Orchestrator (created by Go migration) | One row per supervisor cycle, with `execution_notes` |
| `orchestrator_voice_calls` | Orchestrator (created by Go migration) | Voice-call ledger |
| `ai_chat_sessions`, `ai_chat_messages` | Orchestrator (created by Go migration) | Chat history |
| `orchestrator_signals` | Go | Idempotency record for each signal the orchestrator sends |

Schema ownership is important:

- Go runs every migration.
- The orchestrator has **no migrations of its own**.
- The orchestrator's four tables are created by Go migrations `000053`, `000054`, and later migrations. `000059` adds the escalation outcome/id to `orchestrator_signals` and the `orchestrator_zone` escalation origin.
- If the orchestrator needs a schema change, it should almost always be a Go migration, not a Python one.

### 2.2 The two HTTP connections

| Direction | Endpoint | Auth header | Expected status |
|---|---|---|---|
| ML -> Go | `POST /api/v1/internal/flood-predictions` | `X-Internal-Service-Key: <ML key>` | `201 Created` |
| Orchestrator -> Go | `POST /api/v1/internal/orchestrator/region-signals` | `X-Internal-Service-Key: <orchestrator key>` | `200 OK` |

The header name is the same, but the **keys are different**:

| Component | Setting | Go setting it must match |
|---|---|---|
| ML upload | `LITTLELIFE_INGEST_KEY` | `ML_SERVICE_API_KEY` |
| Orchestrator signal | `GO_API_SERVICE_KEY` | `ORCHESTRATOR_SERVICE_API_KEY` |
| Orchestrator admin routes | `INTERNAL_SERVICE_KEY` | not the Go ML or orchestrator key; used by the orchestrator's own admin guard |

The Go module registers them as separate route groups:

```go
internalGroup := rg.Group("/internal")
internalGroup.Use(serviceauth.RequireServiceKey(m.mlServiceAPIKey))
{
    internalGroup.POST("/flood-predictions", m.handler.IngestFloodPredictions)
}

orchestratorGroup := rg.Group("/internal/orchestrator")
orchestratorGroup.Use(serviceauth.RequireServiceKey(m.orchestratorKey))
{
    orchestratorGroup.POST("/region-signals", m.handler.HandleOrchestratorSignal)
}
```

So the ML key cannot call the orchestrator signal route, and the orchestrator key cannot call the ML ingestion route.

### 2.3 The environment mapping

ML side:

```env
LITTLELIFE_API_BASE=http://localhost:8080
LITTLELIFE_INGEST_KEY=<same value as Go ML_SERVICE_API_KEY>
```

Orchestrator side:

```env
DATABASE_URL=postgresql+asyncpg://...
REDIS_URL=redis://localhost:6379/0
GO_API_BASE_URL=http://localhost:8080
GO_API_SERVICE_KEY=<same value as Go ORCHESTRATOR_SERVICE_API_KEY>
INTERNAL_SERVICE_KEY=<orchestrator admin key>
```

Go side:

```env
ML_SERVICE_API_KEY=<same value as ML LITTLELIFE_INGEST_KEY>
ORCHESTRATOR_SERVICE_API_KEY=<same value as orchestrator GO_API_SERVICE_KEY>
```

Production notes:

- `ML_SERVICE_API_KEY` and `ORCHESTRATOR_SERVICE_API_KEY` must not be the same secret.
- `PUBLIC_API_URL` in the orchestrator must be a public HTTPS URL if Twilio calls the voice webhooks.
- Never commit `.env`, `kaggle.json`, or service keys.

---

## 3. End-to-end narrative

```mermaid
flowchart TD
    classDef ml fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a;
    classDef go fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#064e3b;
    classDef orc fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#78350f;
    classDef db fill:#faf5ff,stroke:#a855f7,stroke-width:1.5px,color:#581c87;
    classDef citizen fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;

    subgraph ML["littlelife-ml"]
        T["trigger.py<br/>Sentinel-1 poll"]
        P["preprocess.py<br/>4 weeks -> normalized tensors"]
        I["predict.py<br/>model -> masks + polygons"]
        U["upload.py<br/>clean + batch"]
        T --> P --> I --> U
    end

    subgraph GO["littlelifego - Go API + PostGIS"]
        ING["POST /api/v1/internal/flood-predictions<br/>ML service key"]
        FDB[("flood_predictions<br/>hazard_zones")]
        IMM["Immediate fusion<br/>raiseFloodAlerts / EvaluateRegion"]
        SIG["POST /api/v1/internal/orchestrator/region-signals<br/>orchestrator key"]
        AREA["Area alert<br/>staff notice<br/>formal escalation"]
        OUT[("alerts / alert_deliveries / outbox")]
        ING --> FDB
        FDB --> IMM --> OUT
        SIG --> AREA --> OUT
    end

    subgraph ORC["littlelife-agenticOrchestrator"]
        SUP["Supervisor every 60 s<br/>Redis lock + decision run"]
        SURV["Surveillance<br/>0.6 AI + 0.4 reports<br/>state machine"]
        HAND["Signal handoff<br/>idempotency + retry"]
        SUP --> SURV --> HAND
    end

    REP[("incident_reports<br/>verified/in_progress<br/>last 24 h")] --> SURV
    SH[("shelters<br/>open + capacity")] -.-> SURV
    U -->|"201 + ingested/skipped"| ING
    FDB -->|"fresh high zones<br/>valid_from <= now < valid_until"| SURV
    HAND -->|"escalate / stand_down"| SIG
    OUT --> CIT["Web / Mobile / SMS / Push / Voice"]

    CHAT["Chat + voice + admin telemetry"] -.-> FDB
    CHAT -.-> REP
    CHAT -.-> AID[("aid_requests")]
    ADM["Admin trigger<br/>/api/v1/admin/orchestrator/trigger"] --> SUP

    class T,P,I,U ml;
    class ING,FDB,IMM,SIG,AREA,OUT go;
    class SUP,SURV,HAND,CHAT orc;
    class REP,SH,AID db;
    class CIT,ADM citizen;
```

> This combined view is split into two standalone diagrams in **Appendix A**: the **autonomous** pipeline (ML -> Go -> citizens, no orchestrator) and the **agentic** pipeline (orchestrator surveillance -> signals -> Go action).

### The timeline

1. **ML triggers.** `trigger.py` polls GEE for the latest Sentinel-1 acquisition over Pakistan. If it is newer than `last_processed_s1_date.json`, it starts preprocess -> predict -> upload.
2. **ML builds a forecast.** `preprocess.py` downloads four weeks, extracts 128x128 patches, normalizes them, and writes `inference_data.npz`. `predict.py` runs the model, thresholds at 0.5, and writes `predictions_masks.npz` and `predictions.json`.
3. **ML uploads.** `upload.py` cleans the polygons, drops confidence below 0.01, batches at 500 tiles / ~5 MB, and sends each batch to Go.
4. **Go ingests.** Go validates the request, computes `risk_level` from `confidence_score`, stores a `flood_predictions` + `hazard_zones` pair per tile, and resolves older AI zones when a newer run arrives.
5. **Go can alert immediately.** After the ingestion transaction commits, `raiseFloodAlerts` evaluates the high-risk zones. If the forecast stands alone, it can raise a forecast warning. If verified ground reports agree, it can raise one fused warning.
6. **Orchestrator watches.** Every 60 seconds, the supervisor cycle reads fresh high-risk AI zones, recent verified flooding reports, and shelter telemetry from the shared database.
7. **Orchestrator scores.** Each district gets a composite score:
   `0.6 * AI confidence + 0.4 * min(reports, 10) / 10`.
8. **Orchestrator state machine.** A district must stay above 0.70 for 2 consecutive cycles before it emits `escalate`; it must stay below 0.60 for 3 consecutive cycles before it emits `stand_down`.
9. **Orchestrator signals Go.** The handoff client sends `escalate` or `stand_down` with an idempotency key.
10. **Go acts.** On `escalate`, Go sends one warning to the people located inside the district's active high-risk flood polygons, notifies staff, and raises a formal escalation for human follow-up. On `stand_down`, Go only notifies staff; it does not close the alert.
11. **Citizens receive.** Go's alerting pipeline owns delivery, retries, priority lanes, and per-person channel preferences. Web and mobile read the resulting alerts.
12. **Operators can inspect.** The orchestrator exposes decision runs, monitoring, live summary, queue metrics, and voice-call ledger through admin endpoints.

---

## 4. ML side: what reaches Go

### 4.1 The upload payload

From `littlelife-ml/src/upload.py`:

```json
{
  "model_version": "convlstm-unet-v3",
  "valid_from": "2026-09-02T00:00:00Z",
  "valid_until": "2026-09-04T00:00:00Z",
  "tiles": [
    {
      "boundary": {
        "type": "Polygon",
        "coordinates": [[[67.1, 24.2], [67.2, 24.2], [67.2, 24.3], [67.1, 24.2]]]
      },
      "confidence_score": 0.8421
    }
  ]
}
```

The client enforces:

- `confidence_score` finite and in `[0, 1]`
- drop `< 0.01`
- geometry parsed by Shapely
- `make_valid`, `force_2d`, `set_precision(1e-6)`
- MultiPolygons split into Polygons
- empty, invalid, zero-area, and out-of-bounds polygons dropped
- duplicates by `(WKB, rounded confidence)` dropped
- max 500 tiles per request
- max ~5 MB per request
- 0.25 s pause between batches
- stops on the first non-201 response
- does **not** auto-retry

### 4.2 What Go does with it

Go computes the risk level itself; it never trusts a caller-supplied risk level:

```text
confidence < 0.01  -> skipped, not stored
confidence < 0.34  -> low
confidence < 0.67  -> medium
confidence >= 0.67 -> high
```

Each stored tile creates:

```text
flood_predictions row
hazard_zones row (source = ai_prediction, status = active, risk_level = computed)
```

### 4.3 Why `valid_from` matters

Every tile in one model run shares the same `valid_from`. Go uses it as the **run identity**:

- a newer run's first stored batch resolves the active model-made zones of every earlier run
- later batches of the same run do **not** resolve anything
- hand-made zones and report-confirmed zones are never touched

This is how the map avoids showing two model runs at once.

### 4.4 The 48-hour mismatch

The ML config currently publishes:

```text
FORECAST_HORIZON_HOURS = 48
```

So `valid_until` is only 48 hours after `valid_from`.

But the model's actual forecast is weekly. The orchestrator only reads zones while:

```text
valid_from <= now < valid_until
```

So after 48 hours, the AI half of the score disappears even if the weekly forecast is still conceptually valid. If no new ML upload arrives, the district falls back to reports only and can eventually emit `stand_down`.

This is a real integration issue. If the API window is meant to represent the full weekly forecast, set `FORECAST_HORIZON_HOURS = 168` or refresh the prediction feed at least every 48 hours.

### 4.5 Other ML-side facts that affect the integration

- `trigger.py` is a single poll, not a daemon. It needs an external scheduler.
- `trigger.py` invokes `upload.py` as a script, and `upload.py` uses `datetime.now(timezone.utc)` as `valid_from` when run directly. The satellite/forecast date is not passed through.
- The raw week cache uses fixed names `week_0.tif` ... `week_3.tif`; clear `data/raw` before a new date or it can reuse stale weeks.
- Prediction confidence is a **patch-level mean** applied to every polygon from that patch, not a per-polygon mean. Go and the orchestrator therefore see repeated confidence values.
- The current polygonizer passes the float probability map to `rasterio.features.shapes`, which can fragment one flood area into many small polygons. The logged 2026 run produced 112,169 polygons from 185 patches.

---

## 5. Go ingestion in detail

### 5.1 Route and transaction

Go route:

```text
POST /api/v1/internal/flood-predictions
X-Internal-Service-Key: <ML_SERVICE_API_KEY>
```

The whole batch commits or fails together. A partial failure does not leave half a run ingested.

### 5.2 Validation and storage

For each tile:

1. Validate confidence, model version, validity window, and boundary.
2. If `confidence < 0.01`, count it as skipped and store nothing.
3. Save `flood_predictions`.
4. Save `hazard_zones` with the computed risk level and source `ai_prediction`.
5. Return the pair in the response.

After at least one pair is stored, Go resolves the active AI zones of earlier runs.

If every tile is skipped, `pairs` is empty and no supersession occurs. The old run stays active until its own `valid_until`.

### 5.3 Response

```json
{
  "ingested": [
    {
      "flood_prediction_id": "uuid",
      "hazard_zone_id": "uuid",
      "risk_level": "high",
      "confidence_score": 0.8421,
      "boundary": { "type": "Polygon", "coordinates": [[[...]]] }
    }
  ],
  "skipped": 2
}
```

The ML client checks:

```text
len(ingested) + skipped == len(tiles_sent)
```

It also fails if a batch is entirely skipped.

### 5.4 No idempotency for prediction ingestion

There is no idempotency key on the ML ingestion route. The `valid_from` supersession rule is a run-replacement rule, not a duplicate-batch dedupe rule.

Consequences:

- If a request times out, the ML client stops rather than blindly retrying, because it cannot know whether the batch was stored.
- Duplicate tiles inside the same run are not de-duplicated by Go.
- The ML client's local dedupe only covers one `predictions.json`.
- If a later batch of the same run is retried with the same `valid_from`, it can create duplicate zones for that run.

This is why the upload client's "stop on first error, do not auto-retry" policy exists.

---

## 6. The immediate Go alert path

This path is easy to miss because it is **not** the orchestrator.

After a successful ingestion transaction, Go calls `raiseFloodAlerts` on the ingested pairs. The alert policy is driven by `EvaluateRegion`:

| Evidence | Result |
|---|---|
| Active model-made high-risk zone alone | `forecast_alert_raised`: one warning for the region |
| Forecast + ground evidence agree | `fused_alert_raised`: one fused warning, replacing a lower alert |
| Ground evidence alone | no automatic alert; a person confirming a zone is the normal path |
| Nothing | no action |

Ground evidence means:

- at least 2 confirmed reports, or
- 1 confirmed report + 2 classifier-believed reports, or
- at least 1 active high-risk zone confirmed by a person.

Important rules:

- Only **high-risk** zones auto-alert.
- Low and medium zones stay visible on the map and risk-check route but do not auto-escalate.
- At most one automatic alert is in force per region.
- The fused alert replaces a lower forecast alert; it does not sit beside it.
- The fusion sweep runs periodically in upgrade-only mode: it can upgrade an alert already in force, but it does not start a new one. The default interval is 10 minutes (`FLOOD_FUSION_SWEEP_EVERY`).
- This path runs even if the orchestrator is down.

So the first citizen alert can appear **seconds after ML upload**, before any orchestrator cycle.

---

## 7. Orchestrator surveillance in detail

### 7.1 The supervisor

`MasterSupervisorAgent` is started in the FastAPI lifespan unless `ENV=testing`.

- Runs one cycle immediately.
- Then every `SUPERVISOR_INTERVAL_SECONDS` (default 60 s).
- Uses a Redis distributed lock with a 50 s TTL so two replicas do not run the same cycle.
- If Redis is unavailable, it falls back to an in-process lock; multi-replica safety is weaker.
- Writes one `orchestrator_decision_runs` row per cycle.
- `execution_notes` stores agent timings, surveillance memory, signals, and errors.

A manual admin trigger is available:

```text
POST /api/v1/admin/orchestrator/trigger
X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>
```

It returns `409 Conflict` if a concurrent cycle is already running.

### 7.2 What it reads

The surveillance agent reads only districts that have:

- a fresh, active, model-made **high-risk** zone, or
- a recent verified/in-progress flooding report.

Key conditions:

```sql
hz.status = 'active'
hz.source = 'ai_prediction'
hz.risk_level = 'high'
fp.valid_from <= now
fp.valid_until > now
```

The zone is assigned to a district by `ST_PointOnSurface(hz.boundary)`, so a tile that straddles a border is counted once.

Reports:

```sql
ir.category = 'flooding'
ir.status IN ('verified', 'in_progress')
coalesce(ir.verified_at, ir.created_at) >= now - 24 hours
ST_Intersects(district.boundary, ir.location)
```

Shelters:

```sql
s.status = 'open'
capacity_total, capacity_current
```

Shelters are included in the monitoring notes but are **not** part of the risk score.

### 7.3 The score

```text
AI confidence = max(fp.confidence_score) across the district's fresh high zones
report weight = min(verified_reports, 10) / 10
composite = 0.6 * AI confidence + 0.4 * report weight
```

Important consequences:

- Multiple AI tiles do not add up; the district uses the **maximum confidence**.
- No AI zone means the AI term is 0.
- Reports alone can reach at most **0.40**.
- AI alone can reach at most **0.60**.
- The elevate threshold is **0.70**, so the orchestrator cannot elevate on forecast alone or reports alone. It needs both.
- At maximum AI confidence, 3 reports give `0.6 + 0.12 = 0.72`; at 0.96 AI confidence, 4 reports give `0.576 + 0.16 = 0.736`.
- The immediate Go fusion path is what handles forecast-only alerts. The orchestrator is a **sustained, corroborated** risk layer.

### 7.4 The state machine

| Threshold | Value | Meaning |
|---|---|---|
| `WATCH_THRESHOLD` | 0.50 | Shown in monitoring; no signal |
| `ELEVATE_THRESHOLD` | 0.70 | Must hold for 2 consecutive cycles to emit `escalate` |
| `EXIT_THRESHOLD` | 0.60 | Must stay below for 3 consecutive cycles to emit `stand_down` |
| `ELEVATE_CONFIRM_CYCLES` | 2 | Prevents a single noisy reading from alerting |
| `EXIT_CONFIRM_CYCLES` | 3 | Prevents a single quiet reading from standing down |
| `REPORT_WINDOW_HOURS` | 24 | Only recent reports count |

State transitions:

```text
normal -> watch       when score >= 0.50
watch -> elevated     after 2 consecutive cycles >= 0.70, emits escalate
elevated -> elevated  while score >= 0.60
elevated -> watch/normal after 3 consecutive cycles < 0.60, emits stand_down
```

Signals are emitted only on edges, never on every cycle at the same level.

### 7.5 Memory

Each cycle reads the previous cycle's memory from:

```text
orchestrator_decision_runs.execution_notes->'surveillance'->'memory'
```

The memory stores each district's state and streaks. If a district was elevated but now has no fresh AI zone and no reports, it is still evaluated with empty inputs so it can exit cleanly.

This is how the system avoids being stuck elevated forever after the data disappears.

---

## 8. Signal handoff

The handoff client sends:

```json
{
  "idempotency_key": "<run_id>:<region_id>:<signal>",
  "region_id": "uuid",
  "signal": "escalate",
  "score": 0.82,
  "reason": "score 0.82 from AI confidence 0.96 and 4 verified flooding report(s) at or above 0.70 for 2 cycles",
  "is_test": false
}
```

Rules:

- 3 attempts per send.
- Retry delays: 0.5 s, then 1.5 s.
- HTTP 200 is success.
- HTTP 5xx or 429 is retryable.
- HTTP 4xx is rejected and not retried.
- If `GO_API_SERVICE_KEY` is empty, nothing is sent; the cycle records `not_sent`.
- Undelivered signals stay in memory and are retried next cycle with the same key.
- A signal older than `SIGNAL_RETRY_MAX_AGE_MINUTES` (default 30) is dropped.
- One pending signal is kept per region; the latest undelivered signal is the one that still matters.

The idempotency key means a retry is harmless: Go returns what the first call did instead of alerting twice.

---

## 9. Go signal handling

### 9.1 The route

```text
POST /api/v1/internal/orchestrator/region-signals
X-Internal-Service-Key: <ORCHESTRATOR_SERVICE_API_KEY>
```

The Go route returns **200**, not 201.

### 9.2 `escalate`

For an `escalate` signal:

1. Find the district's active high-risk flood polygons.
2. If an orchestrator alert is already in force for that district:
   - do not send a second alert
   - still consider the formal escalation
   - return `already_active`
3. Otherwise send **one warning** to the people whose stored location is inside the district's active high-risk flood polygons.
4. If nobody is inside the polygons:
   - save no alert (it would block the next one)
   - still notify staff
   - return `no_audience`
5. Notify staff covering the district.
6. Raise a formal escalation for the district's largest active high-risk flood zone:
   - to the NGO assigned to the district, or
   - to the platform admin queue if no NGO is assigned
   - if one is already open, return `already_open`
7. Return the outcome.

The alert is **warning**, never `critical_emergency`. Critical escalation is a human decision.

### 9.3 `stand_down`

For a `stand_down` signal:

- If an orchestrator alert is active, notify staff so a person can review and close it.
- Do **not** close the alert automatically.
- Return `staff_notified` or `nothing_active`.

### 9.4 Idempotency

Go stores each signal in `orchestrator_signals` keyed by `idempotency_key`.

- Max key length: 128 characters.
- A replay returns the first outcome with `replayed: true`.
- The effects happen first and the record last; a crash can at worst repeat a staff notice, never a second alert, because the one-alert-in-force rule guards the alert.

### 9.5 Response

```json
{
  "outcome": "alert_raised",
  "alert_id": "uuid",
  "recipients": 42,
  "staff_notified": 3,
  "escalation": "raised_to_ngo",
  "escalation_id": "uuid",
  "replayed": false
}
```

Outcomes:

| Outcome | Meaning |
|---|---|
| `alert_raised` | A warning was sent to people inside the polygons |
| `already_active` | An orchestrator alert is already in force; no second alert |
| `no_audience` | Nobody is inside the polygons; no alert saved, staff told |
| `staff_notified` | A stand-down notice reached staff |
| `nothing_active` | Stand-down with no alert in force |

---

## 10. The two alert paths

This is the most important thing to explain in a presentation.

| | Immediate Go path | Orchestrator path |
|---|---|---|
| Trigger | ML ingestion | 60 s supervisor cycle |
| Input | Fresh high-risk AI zones + ground evidence | Same fresh zones + 24 h verified reports |
| Decision | Fusion rule: forecast alone, or forecast + ground | State machine on composite score, 2/3 cycle confirmation |
| Audience | People in the region (forecast/fused alert) | People located inside the district's high-risk polygons |
| Severity | `warning` | `warning` |
| Alert source | Go automatic alert source | `agentic_orchestrator` |
| Duplicate control | One automatic alert per region | One orchestrator alert per region |
| Human follow-up | Optional | Formal escalation to NGO/platform |
| Works if orchestrator is down? | Yes | No |
| Works if ML never uploads? | No | Reports can still inform monitoring, but no AI zone, so score <= 0.40 |

They are complementary, not duplicates:

- Go's immediate path answers: **"The forecast just arrived; should we warn this region now?"**
- The orchestrator answers: **"Has the district stayed dangerous long enough, and do people on the ground agree, that we should escalate and formally hand it to a human?"**

Both can exist for the same event because they have different scopes and sources. The orchestrator's `ActiveAreaAlert` check is specifically for its own `agentic_orchestrator` alert, not the Go forecast/fused alert.

---

## 11. Citizen and operator surfaces

### 11.1 Alerts and map

Go owns:

- `alerts`
- `alert_deliveries`
- priority lanes
- per-person channel preferences
- retries
- outbox
- audit

Web and mobile read those rows. The public map shows medium and high risk zones; low zones stay internal.

### 11.2 Chat

The orchestrator mounts:

```text
POST /api/v1/chat/sessions
POST /api/v1/chat/sessions/{id}/messages
GET  /api/v1/chat/sessions/{id}/messages
```

No authentication, by design for citizens.

Chat uses Gemini 2.0 Flash function calling when `GEMINI_API_KEY` exists; otherwise a keyword-based simulation.

Tools:

| Tool | What it does |
|---|---|
| `check_local_flood_risk` | PostGIS point-in-polygon check against active `hazard_zones` |
| `find_nearest_open_shelter` | Nearest open shelter with available capacity |
| `create_emergency_aid_ticket` | Inserts a critical pending `aid_requests` row |

Known limitations:

- The live Gemini path executes tools but does not send the tool results back for a second model turn.
- The shelter tool references `capacity`, `current_occupancy`, and `is_active`, while the Go schema uses `capacity_total`, `capacity_current`, and `status`.
- Guest aid tickets use a random `requester_account_id`, which can violate the FK.
- Chat writes `aid_requests` directly, contradicting the "orchestrator never writes operational tables" principle.
- No rate limiting or abuse control in this service.

### 11.3 Voice

Opt-in via:

```env
SUPERVISOR_AGENTS=telephony
```

Flow:

1. Scan unacknowledged `critical_emergency` alert deliveries older than 15 minutes.
2. Normalize the phone number to E.164.
3. Insert an `orchestrator_voice_calls` ledger row.
4. Call Twilio with the TwiML URL and status callback.
5. TwiML plays Urdu (`Polly.Gul`) then English (`Polly.Joanna`) and gathers one digit.
6. `1` marks the delivery safe.
7. `2` marks `need_help` and creates a critical `aid_requests` row.
8. Status callbacks update the ledger.

Known limitations:

- The query references `profiles.phone_number` / `profiles.location`; the Go schema uses `phone_e164` and a different location column.
- The aid insert references priority columns that may not exist.
- Twilio signature validation is implemented but not called by the routes.
- Routes are unauthenticated and there is no rate limiting.
- It spends real money per minute, so it is off by default.

### 11.4 Admin telemetry

Orchestrator admin routes require `X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`:

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/admin/orchestrator/decision-runs` | Paginated cycle audit |
| `GET /api/v1/admin/orchestrator/decision-runs/{id}` | One cycle's full notes |
| `GET /api/v1/admin/orchestrator/monitoring` | Last cycle's district watch/elevated view, signals, thresholds |
| `POST /api/v1/admin/orchestrator/trigger` | Manual cycle |
| `GET /api/v1/admin/orchestrator/voice-calls` | Voice-call ledger |
| `GET /api/v1/admin/orchestrator/queue-metrics` | Aid queue counts and top urgent tickets |
| `GET /api/v1/admin/orchestrator/live-summary` | Dashboard summary |

`execution_notes` is the main debugging surface:

```json
{
  "surveillance": {
    "regions_evaluated": 12,
    "watch": 4,
    "elevated": 1,
    "regions": [],
    "signals": [],
    "memory": {}
  },
  "signals": [],
  "signals_pending_handoff": 0,
  "workers_disabled": ["aid_prioritizer", "escalation", "telephony"],
  "agent_timings_ms": {},
  "total_cycle_latency_ms": 1234
}
```

---

## 12. Failure and idempotency behaviour

| Situation | Behaviour |
|---|---|
| ML GEE download fails | `trigger.py` aborts; tracking date is not advanced; next run retries |
| ML upload non-201 | `upload.py` raises and stops; no retry; earlier batches remain stored |
| ML upload times out | Client cannot know if stored; stops; do not blindly retry |
| ML sends duplicate tile in same run | Go has no dedupe; duplicate zones possible |
| ML sends all tiles below 0.01 | Go returns 201 with all skipped; ML client treats all-skipped batch as failure |
| New ML run stored | Older AI zones resolved in the same transaction |
| New ML run all skipped | No supersession; old run stays until its valid window ends |
| Go immediate alert fails | Logged; ingestion still succeeds; next batch/sweep can catch it |
| Orchestrator cycle fails | Decision run marked `failed`; loop continues |
| Orchestrator replica crash | Redis lock expires after 50 s; another replica can run |
| Orchestrator signal 5xx/429 | Retried next cycle, same key, up to 30 minutes |
| Orchestrator signal 4xx | Rejected; not retried |
| Duplicate signal | Go returns replayed outcome; no second alert |
| Go signal route down | Signals stay pending and retry |
| No `GO_API_SERVICE_KEY` | Signals recorded `not_sent`; no alert |
| No audience inside polygons | No alert saved; staff still notified |
| Stand-down | Staff notified; alert not auto-closed |

---

## 13. Security and trust boundaries

| Boundary | Current state |
|---|---|
| ML -> Go ingestion | Shared secret `ML_SERVICE_API_KEY` |
| Orchestrator -> Go signal | Separate shared secret `ORCHESTRATOR_SERVICE_API_KEY` |
| Operator/admin telemetry | `X-Internal-Service-Key` against `INTERNAL_SERVICE_KEY` |
| Citizen chat | Unauthenticated, by design; no rate limiting in this service |
| Twilio webhooks | Unauthenticated; signature helper exists but routes do not call it |
| CORS | `allow_origins=["*"]` |
| `/metrics` | Static zero values, not real Prometheus metrics |
| Deployment | No Dockerfile; assumes a Python process with dependencies |
| Secrets | `.env` must never be committed |

The critical separation is that the ML pipeline cannot send orchestrator signals, and the orchestrator cannot ingest predictions. That prevents one compromised or buggy service from performing the other's privileged action.

---

## 14. Runbook: how to verify the integration locally

### 14.1 Start the dependencies

1. Postgres 17 + PostGIS with the Go schema applied.
2. Redis (optional; the orchestrator falls back to an in-process lock).
3. Go API.
4. Orchestrator.

### 14.2 Set matching keys

Go:

```env
ML_SERVICE_API_KEY=ml-secret
ORCHESTRATOR_SERVICE_API_KEY=orchestrator-secret
```

ML:

```env
LITTLELIFE_API_BASE=http://localhost:8080
LITTLELIFE_INGEST_KEY=ml-secret
```

Orchestrator:

```env
DATABASE_URL=postgresql+asyncpg://...
REDIS_URL=redis://localhost:6379/0
GO_API_BASE_URL=http://localhost:8080
GO_API_SERVICE_KEY=orchestrator-secret
INTERNAL_SERVICE_KEY=admin-secret
SUPERVISOR_AGENTS=
```

### 14.3 Test the signal route directly

```bash
curl -X POST http://localhost:8080/api/v1/internal/orchestrator/region-signals \
  -H "X-Internal-Service-Key: orchestrator-secret" \
  -H "Content-Type: application/json" \
  -d '{
    "idempotency_key": "drill-2026-09-02-region1-escalate",
    "region_id": "<existing district uuid>",
    "signal": "escalate",
    "score": 0.82,
    "reason": "manual drill",
    "is_test": true
  }'
```

Expect HTTP 200 with `outcome`, `recipients`, `staff_notified`, and possibly `escalation`.

### 14.4 Test the ML upload

Run:

```bash
python src/trigger.py
```

or step by step:

```bash
python src/preprocess.py 2026-09-02
python src/predict.py
python src/upload.py
```

Then verify:

- `flood_predictions` and `hazard_zones` rows exist.
- `hazard_zones.risk_level` is computed by Go.
- The latest run superseded older AI zones.
- The orchestrator monitoring view shows the district.
- After 2 cycles above 0.70, an `escalate` signal exists in `orchestrator_decision_runs`.
- `orchestrator_signals` has the signal record.
- `alerts` has the area warning (or `no_audience` is recorded).
- `escalations` has the formal escalation when applicable.

### 14.5 Manual orchestrator cycle

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/admin/orchestrator/trigger `
  -Headers @{ "X-Internal-Service-Key" = "admin-secret" }
```

Then inspect:

```text
GET /api/v1/admin/orchestrator/decision-runs?limit=1
GET /api/v1/admin/orchestrator/monitoring
```

---

## 15. Presentation Q&A

**Q1. How do the ML pipeline and the orchestrator connect?**
A: They do not call each other. ML uploads predictions to the Go API. Go stores them in PostGIS. The orchestrator reads the shared database, scores districts, and sends signals back to Go. Go owns all alerts.

**Q2. Why not let ML call the orchestrator directly?**
A: Because ML should not own operational alert policy. Go already owns alerts, deliveries, audit, and escalation. Inserting the orchestrator between ML and Go would create two action paths and two sources of truth. The database is the clean handoff.

**Q3. What exactly does ML send?**
A: A model version, a validity window, and a list of polygons with confidence scores. Go computes the risk level; ML never sends `risk_level`.

**Q4. What does Go do with the upload?**
A: It validates each tile, stores a `flood_predictions` row and a `hazard_zones` row, and resolves older AI zones when a newer run arrives. It also triggers the immediate fusion alert path after commit.

**Q5. What does the orchestrator read?**
A: Active high-risk AI zones with a fresh validity window, verified/in-progress flooding reports from the last 24 hours, and shelter capacity. It does not read the ML model directly.

**Q6. What is the district score?**
A: `0.6 * max AI confidence + 0.4 * min(verified reports, 10) / 10`.

**Q7. Why 0.6 and 0.4?**
A: It weights the forecast as the stronger signal but requires ground corroboration to reach the elevate threshold. The weights are first-guess policy constants, not learned parameters.

**Q8. Why can't the orchestrator elevate on AI alone?**
A: Because the AI term maxes out at 0.60 and the elevate threshold is 0.70. It needs reports. Forecast-only alerts are handled by Go's immediate fusion path.

**Q9. Why 2 cycles to escalate and 3 to stand down?**
A: To avoid alerting on one noisy reading and to avoid standing down too quickly. The state machine is deliberately asymmetric: fast to escalate, slower to relax.

**Q10. What happens if the orchestrator is down?**
A: Go still ingests predictions and still runs its immediate fusion alerts. Only the sustained district scoring, area alert, and formal escalation wait.

**Q11. What happens if ML stops uploading?**
A: The fresh AI zone disappears when `valid_until` passes, the AI term drops to zero, the score falls to reports only, and after 3 cycles the orchestrator can emit `stand_down`.

**Q12. Is the 48-hour window correct for a weekly forecast?**
A: No. The model forecasts a week, but `FORECAST_HORIZON_HOURS` is 48. That means the orchestrator stops seeing the AI evidence after 48 hours. It should be raised to 168 hours or the feed should be refreshed.

**Q13. How is duplicate alerting prevented?**
A: Two layers. Go allows at most one automatic alert per region and at most one orchestrator area alert per region. The orchestrator also sends idempotency keys, and Go stores them in `orchestrator_signals`, so a retry returns the first outcome.

**Q14. What if nobody is inside the flood polygons?**
A: Go records `no_audience`, saves no alert, and still notifies staff. That avoids an empty alert blocking the next real one.

**Q15. Does `stand_down` close the alert?**
A: No. It notifies staff so a person can review and resolve it. The system never closes a citizen alert automatically.

**Q16. What is "agentic" here?**
A: The orchestrator is a multi-agent service in the software-engineering sense: a supervisor, a surveillance agent, a signal handoff, a chat agent, and optional voice/aid agents. The alert decisions are deterministic rules, not an LLM. Gemini is used only for citizen chat.

**Q17. Who can raise a critical alert?**
A: A human. The orchestrator and Go's automatic paths raise `warning` only. Critical escalation is a person's decision.

**Q18. What happens if the ML upload is retried after a timeout?**
A: It should not be blindly retried. The ML ingestion route has no idempotency key. `valid_from` replaces older runs, but it does not dedupe duplicate tiles in the same run. The safe policy is to stop and investigate.

**Q19. How does a report reach the orchestrator?**
A: It is an `incident_reports` row with `category='flooding'`, status `verified` or `in_progress`, inside the last 24 hours, spatially intersecting the district.

**Q20. What are the biggest integration gaps?**
A: The 48-hour vs one-week window, patch-level confidence, no prediction idempotency, the orchestrator's chat/voice writing `aid_requests` directly, schema drift in the disabled voice worker, unauthenticated citizen/webhook routes, and static metrics.

---

## 16. Known gaps and honest caveats

1. **48-hour validity vs weekly forecast.** The orchestrator sees AI evidence for only 48 hours. This is the most important integration mismatch.
2. **`valid_from` is "now", not the forecast date.** `upload.py` uses the current time when run directly; `trigger.py` does not pass the satellite date through.
3. **No prediction idempotency.** Do not auto-retry a timed-out ML upload.
4. **Patch-level confidence.** Every polygon from one patch shares the patch mean, so repeated confidence values are normal.
5. **Polygon fragmentation.** The current polygonizer can produce many tiny polygons from one flood area, inflating zone counts.
6. **Orchestrator chat writes aid requests directly.** This contradicts the "Go acts" principle. Guest tickets can also violate the account FK.
7. **Voice worker schema drift.** `profiles.phone_number` vs `phone_e164`, location column mismatch, and priority columns. Keep `telephony` off until fixed.
8. **Twilio signature validation is not wired.** Do not expose voice webhooks publicly.
9. **Chat and voice are unauthenticated and not rate-limited.** Put abuse controls at the gateway.
10. **Opt-in workers are off.** `SUPERVISOR_AGENTS=""` is the safe default. `aid_prioritizer` and `escalation` are superseded by Go.
11. **CORS is `*` and `/metrics` is static.** Operational hardening is incomplete.
12. **Surveillance uses `incident_reports.status`, not `review_state`.** Go's credibility taxonomy distinguishes `official` and `ai_verified`; the surveillance SQL counts `verified`/`in_progress`. Reconcile this if the report mix matters.
13. **Go's immediate fusion path and the orchestrator path are separate.** They can both alert for the same event with different scopes. Explain that clearly rather than calling it duplication.
14. **ML `model.py` is a fragment.** `predict.py` is the runnable architecture; don't present `model.py` as executable.
15. **ML raw week cache uses fixed filenames.** Clear `data/raw` before a new run.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| ML | `littlelife-ml`, the flood forecasting pipeline |
| Go | `littlelifego`, the operational backend |
| Orchestrator | `littlelife-agenticOrchestrator`, the Python multi-agent service |
| AI zone | A `hazard_zones` row with `source='ai_prediction'` |
| Fresh zone | A zone whose prediction has `valid_from <= now < valid_until` |
| Composite risk | `0.6 * AI confidence + 0.4 * report weight` |
| Watch | Score >= 0.50, visible in monitoring, no signal |
| Elevated | Score >= 0.70 for 2 cycles, emits `escalate` |
| Stand-down | Score < 0.60 for 3 cycles, emits `stand_down` |
| Area alert | Warning to people located inside the district's high-risk polygons |
| Fused alert | One warning when the forecast and ground reports agree |
| Formal escalation | Human follow-up about the district's largest high-risk zone |
| Idempotency key | A key that makes a retried signal safe |
| Decision run | One supervisor cycle, stored in `orchestrator_decision_runs` |
| Pending signal | A signal that could not be delivered and will retry |
| Replayed | Go has seen the idempotency key before and returned the first outcome |

---

## Appendix A — Mermaid source

The combined diagram is split into two standalone files:

```text
littlelife-ml/docs/diagrams/autonomous_pipeline.mmd
littlelife-ml/docs/diagrams/agentic_pipeline.mmd
```

A.1 is the path that works without the orchestrator. A.2 is the sustained, corroborated layer that adds formal escalation.

### A.1 Autonomous pipeline

```text
littlelife-ml/docs/diagrams/autonomous_pipeline.mmd
```

```mermaid
flowchart TD
    classDef ml fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a;
    classDef go fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#064e3b;
    classDef db fill:#faf5ff,stroke:#a855f7,stroke-width:1.5px,color:#581c87;
    classDef citizen fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;
    classDef note fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#78350f;

    subgraph ML["littlelife-ml - forecast producer"]
        T["trigger.py<br/>poll Sentinel-1 via GEE"]
        P["preprocess.py<br/>4 weeks -> 128x128 tensors"]
        I["predict.py<br/>ResNet-34 + ConvLSTM + U-Net<br/>masks -> polygons"]
        U["upload.py<br/>clean, dedupe, batch 500 / ~5 MB"]
        T --> P --> I --> U
    end

    subgraph GO["littlelifego - Go API + PostGIS"]
        ING["POST /api/v1/internal/flood-predictions<br/>X-Internal-Service-Key: ML key"]
        STORE[("flood_predictions + hazard_zones<br/>risk_level computed by Go<br/>newer run supersedes older AI zones")]
        IMM["Immediate fusion<br/>raiseFloodAlerts / EvaluateRegion"]
        SWEEP["Fusion sweep every 10 min<br/>upgrade-only"]
        OUT[("alerts / alert_deliveries / outbox")]
        ING --> STORE
        STORE --> IMM
        IMM --> OUT
        SWEEP -.->|"upgrade an in-force alert"| OUT
    end

    U -->|"batch -> 201 ingested/skipped"| ING
    OUT --> CIT["Citizens<br/>Web / Mobile / SMS / Push / Voice"]

    NOTE["Works even if the orchestrator is down.<br/>Forecast-only -> forecast warning.<br/>Forecast + ground evidence agree -> one fused warning.<br/>Severity is always warning, never critical."]
    IMM -.-> NOTE

    class T,P,I,U ml;
    class ING,STORE,IMM,SWEEP,OUT go;
    class CIT citizen;
    class NOTE note;
```

### A.2 Agentic pipeline

```text
littlelife-ml/docs/diagrams/agentic_pipeline.mmd
```

```mermaid
flowchart TD
    classDef go fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#064e3b;
    classDef orc fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#78350f;
    classDef db fill:#faf5ff,stroke:#a855f7,stroke-width:1.5px,color:#581c87;
    classDef citizen fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;
    classDef ai fill:#eef2ff,stroke:#6366f1,stroke-width:1.5px,color:#312e81;
    classDef note fill:#fff1f2,stroke:#f43f5e,stroke-width:2px,color:#881337;

    subgraph AIEXT["External AI providers"]
        OAI["OpenAI Realtime<br/>speech-to-speech voice"]
        LLM["LLM function calling<br/>Gemini / OpenAI"]
    end

    subgraph DB["Shared PostGIS - written by Go"]
        Z[("hazard_zones + flood_predictions<br/>fresh high AI zones")]
        R[("incident_reports<br/>verified/in_progress, last 24 h")]
        SH[("shelters<br/>open + capacity")]
        AID[("aid_requests")]
        AL[("alerts + alert_deliveries")]
        ESCDB[("escalations")]
    end

    subgraph ORC["littlelife-agenticOrchestrator - 8-agent swarm"]
        SUP["Agent 1 - Supervisor<br/>60 s cycle, Redis lock, decision run"]
        SURV["Agent 2 - Hazard Surveillance<br/>0.6 AI + 0.4 reports, state machine"]
        ALERT["Agent 3 - Alerting<br/>geofenced escalate / stand_down"]
        VOICE["Agent 4 - Voice Telephony<br/>OpenAI outbound IVR"]
        CHAT["Agent 5 - Citizen Chatbot<br/>multilingual, spatial tools"]
        AIDP["Agent 6 - Aid Queue Prioritizer<br/>severity, density, proximity, wait"]
        NAV["Agent 7 - Evacuation & Barrier Navigation<br/>safe routes + barrier guidance"]
        ESC["Agent 8 - NGO & Authority Escalation<br/>zone x NGO territory -> ticket"]

        SUP --> SURV
        SUP --> VOICE
        SUP --> AIDP
        SUP --> ESC
        SURV --> ALERT
    end

    subgraph GO["littlelifego - Go API + PostGIS"]
        SIG["POST /internal/orchestrator/region-signals<br/>orchestrator key"]
        AREA["escalate -> area warning to people<br/>inside high-risk polygons + staff notice"]
        SD["stand_down -> staff notice only, never auto-close"]
        GOESC["Go raises formal escalation<br/>to NGO / platform admin"]
        OUT[("alerts / deliveries / outbox")]
        RELIEF["Go relief + navigation module"]
        SIG --> AREA --> OUT
        SIG --> SD
        SIG --> GOESC --> ESCDB
    end

    Z -->|"fresh high zones"| SURV
    R --> SURV
    SH -.->|"monitoring / strain"| SURV
    ALERT -->|"escalate / stand_down"| SIG
    OUT --> CIT["Citizens<br/>web / mobile / SMS / push / voice"]

    SURV -->|"active high zones"| ESC
    ESC -->|"open escalation"| GOESC

    AL -->|"critical, unacked 15 min"| VOICE
    VOICE -->|"call + status (safe / need_help)"| AL
    VOICE -->|"need_help -> aid ticket"| AID
    VOICE -.-> OAI

    CIT <-->|"chat sessions"| CHAT
    CHAT -.-> Z
    CHAT -.-> SH
    CHAT -->|"emergency aid ticket"| AID
    CHAT -.-> LLM

    AID --> AIDP
    AIDP -->|"ranked queue"| RELIEF

    Z --> NAV
    SH --> NAV
    NAV -->|"routes + barriers"| CIT

    NOTE["Orchestrator never writes the citizen alert: it signals Go,<br/>and Go owns delivery, audit and the formal escalation.<br/>Severity is always warning; critical is a human decision."]
    ALERT -.-> NOTE

    class SUP,SURV,ALERT,VOICE,CHAT,AIDP,NAV,ESC orc;
    class SIG,AREA,SD,GOESC,OUT,RELIEF go;
    class Z,R,SH,AID,AL,ESCDB db;
    class CIT citizen;
    class OAI,LLM ai;
    class NOTE note;
```

## Appendix B — Optional sequence view

Use this if you want to present the timing rather than the architecture.

```mermaid
sequenceDiagram
    autonumber
    participant ML as littlelife-ml
    participant Go as littlelifego
    participant DB as PostGIS
    participant Orc as Agentic Orchestrator
    participant Citizen as Citizen channels

    ML->>Go: POST /internal/flood-predictions (201)
    Go->>DB: store flood_predictions + hazard_zones
    Go->>Go: immediate fusion alert (forecast / fused)
    Go-->>Citizen: warning alert

    loop every 60 s
        Orc->>DB: read fresh high AI zones + 24 h reports + shelters
        DB-->>Orc: district inputs
        Orc->>Orc: score = 0.6 AI + 0.4 reports
        Orc->>Orc: state machine (2 cycles up / 3 cycles down)
        alt escalate edge
            Orc->>Go: POST /internal/orchestrator/region-signals (escalate)
            Go->>DB: find people inside high-risk polygons
            Go->>DB: save area alert + staff notice + escalation
            Go-->>Citizen: warning to people inside polygons
            Go-->>Orc: 200 outcome + recipients
        else stand_down edge
            Orc->>Go: POST /internal/orchestrator/region-signals (stand_down)
            Go->>DB: staff notice only
            Go-->>Orc: 200 staff_notified
        end
    end
```

## Appendix C — Source map

| Topic | File |
|---|---|
| ML config and endpoints | `littlelife-ml/src/config.py` |
| ML upload client | `littlelife-ml/src/upload.py` |
| ML trigger | `littlelife-ml/src/trigger.py` |
| Go route registration | `littlelifego/internal/floodintel/module.go` |
| Go ML ingestion | `littlelifego/internal/floodintel/http/ingest_flood_predictions.go` |
| Go ingestion transaction | `littlelifego/internal/floodintel/app/ingest_flood_predictions.go` |
| Go immediate alerts | `littlelifego/internal/floodintel/app/raise_flood_alerts.go` |
| Go fusion rule | `littlelifego/internal/floodintel/app/fusion.go` |
| Go signal route | `littlelifego/internal/floodintel/http/orchestrator_signal.go` |
| Go signal handling | `littlelifego/internal/floodintel/app/handle_orchestrator_signal.go` |
| Orchestrator supervisor | `littlelife-agenticOrchestrator/app/agents/supervisor.py` |
| Orchestrator surveillance | `littlelife-agenticOrchestrator/app/agents/surveillance.py` |
| Orchestrator signal client | `littlelife-agenticOrchestrator/app/services/go_signal_client.py` |
| Orchestrator signal handoff | `littlelife-agenticOrchestrator/app/services/signal_handoff.py` |
| Orchestrator config | `littlelife-agenticOrchestrator/app/config.py` |
| Orchestrator chat | `littlelife-agenticOrchestrator/app/agents/chat_assistant.py` |
| Orchestrator voice | `littlelife-agenticOrchestrator/app/agents/voice_telephony.py` |
| Orchestrator IVR routes | `littlelife-agenticOrchestrator/app/api/twilio_routes.py` |
| Orchestrator admin routes | `littlelife-agenticOrchestrator/app/api/admin_routes.py` |
| Cross-repo ledger | `littlelife-agenticOrchestrator/CROSS_REPO_CHANGES.md` |
| Orchestrator onboarding | `littlelife-agenticOrchestrator/ONBOARDING_GUIDE.md` |
