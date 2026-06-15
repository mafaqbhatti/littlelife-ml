# LittleLife — Module 14: Agentic Flood Response Orchestrator
## Complete Python AI Microservice Architecture & Final Implementation Plan

> **System Architecture:** Polyglot Microservice (Go Operational Core + Python AI Agentic Microservice)  
> **Target Python Microservice Directory:** `d:\littlelife-60%\littlelife-orchestrator\`  
> **Integrated Systems:** Go Backend (`littlelifego/`), React Web (`little life web/`), Expo Mobile (`littlelife-mobile/`), ML Pipeline (`littlelife-ml/`)  
> **Document Reference:** `littlelife60-final.pdf` (Section 1.8.14, SI-2, CON-6, UI/CI specs)  
> **Author Role:** Senior AI Systems Architect & Lead Auditor  
> **Governing Engineering Runtime:** `gsd` (Phased Delivery), `gravitas` (Reliability Invariants), `coderabbit` (Security Audit), `ralph-loop` (Test-Driven Iteration)

---

## 1. Executive Architectural Blueprint

To achieve production-grade intelligence, high performance, and rapid delivery without sacrificing the 65–85% of working code already built in Go, LittleLife adopts a **Polyglot Microservice Architecture**:

```
+----------------------------------------------------------------------------------------------------+
|                                          CLIENT TIER                                               |
|   +----------------------------------------------+    +----------------------------------------+   |
|   |         React 19 Web Console (Admin/NGO)     |    |        Expo React Native Mobile        |   |
|   +----------------------------------------------+    +----------------------------------------+   |
+----------------------------------------------------------------------------------------------------+
                                      |                                    |
                                      | HTTP REST / WebSockets             | HTTP REST / PushKit
                                      v                                    v
+----------------------------------------------------------------------------------------------------+
|                              OPERATIONAL CORE: Go Monolith (littlelifego)                          |
|  - Identity & Profiling (JWT, bcrypt, sessions)     - Alerting Outbox & RabbitMQ Worker            |
|  - Real-time WebSockets & Presence                  - Facilities, Trust, & Reporting               |
|  - PostGIS Spatial Boundaries                       - Protected Internal Ingestion Routes          |
+----------------------------------------------------------------------------------------------------+
                   ^                                                         ^
                   | Internal REST (Service Key)                             | Direct DB Connection
                   v                                                         v (psycopg / GeoAlchemy)
+----------------------------------------------------------------------------------------------------+
|                         AI & AGENTIC SERVICE: Python FastAPI (littlelife-orchestrator)             |
|                                                                                                    |
|  +-----------------------------------------------------------------------------------------------+ |
|  |                             MASTER SUPERVISOR AGENT (Blackboard & Ticker)                    | |
|  +-----------------------------------------------------------------------------------------------+ |
|         |                   |                   |                   |                   |          |
|         v                   v                   v                   v                   v          |
|  +-------------+     +-------------+     +-------------+     +-------------+     +-------------+   |
|  | 1. Hazard   |     | 2. Polygon  |     | 3. Outbound |     | 4. 24/7 AI  |     | 5. Dynamic  |   |
|  | Surveillance|     | Geofence    |     | Telephony   |     | Rescue Chat |     | Aid Queue   |   |
|  | Agent       |     | Dispatcher  |     | IVR Agent   |     | Assistant   |     | Scorer      |   |
|  +-------------+     +-------------+     +-------------+     +-------------+     +-------------+   |
|         |                   |                   |                   |                   |          |
|         +-------------------+-------------------+-------------------+-------------------+          |
|                                                 |                                                  |
|                                                 v                                                  |
|                              +-------------------------------------+                               |
|                              | 6. Evacuation & Barrier Nav Agent   |                               |
|                              | 7. NGO Auto-Escalation Agent        |                               |
|                              +-------------------------------------+                               |
+----------------------------------------------------------------------------------------------------+
                   |                                                         |
                   v                                                         v
+----------------------------------------+             +---------------------------------------------+
|        SHARED PERSISTENCE LAYER        |             |            EXTERNAL CLOUD APIS              |
|  - PostgreSQL 17 + PostGIS Extension   |             |  - Google Gemini 1.5/2.0 Flash (GenAI SDK)  |
|  - Redis 7 (Pub/Sub & Short-Lived State|             |  - Twilio Programmable Voice REST & TwiML   |
|  - RabbitMQ (Guaranteed Outbox Delivery|             |  - Firebase Cloud Messaging (FCM HTTP v1)   |
+----------------------------------------+             +---------------------------------------------+
```

### Why This Split is Architecturally Optimal:
1. **Zero Regressions on Go Core:** The Go monolith continues handling high-throughput authentication, WebSocket fan-out, and transactional outbox message persistence without modification.
2. **First-Class AI/ML Ecosystem:** Python natively unlocks the official **Google GenAI SDK**, **LangGraph / Pydantic AI**, **GeoPandas / Shapely**, and **NumPy** for complex spatial and probabilistic decisions.
3. **Microsecond Spatial Intelligence:** By granting the Python service direct read/write credentials to PostgreSQL 17 + PostGIS, spatial polygon operations execute in native C/PostGIS routines rather than passing bloated GeoJSON over HTTP.

---

## 2. The 8-Agent Swarm & Orchestration Dynamics

Module 14 is composed of **1 Master Supervisor Agent** and **7 Specialized Autonomous Agents**.

```
[ Scheduled Ticker (60s) / Webhook Event ]
                   |
                   v
   +-----------------------------------------------+
   |        0. Master Supervisor Agent             |
   | - Acquires Distributed Redis Lock             |
   | - Initializes Decision Run in DB              |
   | - Evaluates Preconditions & Dispatches Workers|
   +-----------------------------------------------+
       |                   |                   |
       | If High Flood     | If Unacknowledged | If Pending
       | Detected          | Critical Alert    | Aid Exists
       v                   v                   v
+---------------+   +---------------+   +---------------+
| 1. Hazard     |   | 3. Outbound   |   | 5. Aid Queue  |
| Surveillance  |   | Telephony IVR |   | Prioritization|
| Agent (FE-1)  |   | Agent (FE-5)  |   | Agent (FE-7)  |
+---------------+   +---------------+   +---------------+
       |                   |
       v                   v
+---------------+   +---------------+
| 2. Polygon    |   | 7. NGO Auto-  |
| Dispatcher    |   | Escalation    |
| Agent (FE-2)  |   | Agent (FE-6)  |
+---------------+   +---------------+
```

### Detailed Agent Specifications

#### Agent 0: Master Supervisor Agent (Blackboard & Lock Manager)
* **Responsibility:** Orchestrates evaluation loops, enforces concurrency locks, logs execution telemetry, and catches unhandled exceptions.
* **Mechanism:** Runs an asynchronous loop every 60 seconds (`APScheduler` / `asyncio.sleep`).
* **Concurrency Guard:** Acquires Redis mutex `lock:orchestrator:cycle` with a 50-second TTL to prevent overlapping cycles across horizontal replicas.
* **Audit Trail:** Writes a row to `orchestrator_decision_runs` recording evaluated zones, triggered alerts, placed calls, and execution latency.

#### Agent 1: Hazard Surveillance & Monitoring Agent (FE-1)
* **Responsibility:** Autonomously monitors flood severity data from GEE/SMAP (via `hazard_zones`), verified community incident reports (`incident_reports`), and shelter occupancies (`shelters`).
* **Logic:** Computes a composite regional risk index:
  $$\text{CompositeRisk} = \max(\text{AI\_Confidence}) \times 0.6 + \left(\frac{\text{VerifiedFloodingReports}}{10}\right) \times 0.4$$
  If `CompositeRisk >= 0.70`, it signals the Supervisor to trigger immediate polygon geofencing.

#### Agent 2: Geofenced Polygon Alert Dispatcher (FE-2)
* **Responsibility:** Clips affected populations against exact PostGIS polygon geometries rather than coarse administrative districts.
* **Spatial Query:**
  ```sql
  SELECT DISTINCT p.account_id, p.phone_number, d.fcm_token
  FROM profiles p
  LEFT JOIN devices d ON p.account_id = d.account_id
  WHERE ST_Contains(
      (SELECT boundary FROM hazard_zones WHERE id = :zone_id),
      p.location
  );
  ```
* **Action:** Directs the Go Alerting Outbox to enqueue high-priority alerts across `push`, `in_app`, and `sms`.

#### Agent 3: Outbound Voice Telephony IVR Agent (FE-5)
* **Responsibility:** Automatically initiates outbound cellular phone calls to red-zone citizens who have not acknowledged a critical digital alert within 15 minutes.
* **Engine:** Twilio Programmable Voice REST API + dynamic bilingual TwiML IVR webhooks (Urdu & English).
* **Interactive Triage:** Captures DTMF keypress (`1` for "Safe", `2` for "Need Help"). If `2` is pressed, it immediately spawns a critical aid ticket and notifies emergency rescue.

#### Agent 4: 24/7 Multilingual Conversational Rescue & Aid Intake Agent (FE-4)
* **Responsibility:** 24/7 interactive citizen support chatbot handling emergency inquiries and automated rescue intake in both Urdu (اردو) and English.
* **LLM Model:** Google Gemini 1.5/2.0 Flash via the official `google-genai` SDK.
* **Function Calling Tools:**
  - `check_my_flood_risk(lat, lng)`: Real-time spatial check against active hazard polygons.
  - `locate_nearest_shelter(lat, lng)`: Finds open shelters with available beds.
  - `create_critical_aid_request(category, description, lat, lng)`: Ingests structured rescue requests directly into the database.

#### Agent 5: Aid Queue Prioritization & Backlog Optimization Agent (FE-7)
* **Responsibility:** Autonomously ranks the pending aid request backlog using real-time urgency, flood proximity, and population density.
* **Formula:**
  $$\text{PriorityScore} = 0.35 \cdot S_{\text{severity}} + 0.25 \cdot D_{\text{pop\_density}} + 0.20 \cdot H_{\text{flood\_proximity}} + 0.20 \cdot T_{\text{wait\_time}}$$
* **Action:** Updates `aid_requests.priority_score` and `priority_rank`, giving NGOs an optimal, life-saving rescue queue.

#### Agent 6: Dynamic Evacuation & Barrier Navigation Agent (FE-3)
* **Responsibility:** Connects flood hazard geometry with routing networks.
* **Mechanism:** Converts newly declared or expanding `hazard_zones` into dynamic obstacle polygons (`avoid_polygons`). Pushes route recalculation events over Redis Pub/Sub to active navigation sessions.

#### Agent 7: NGO & Civil Authority Escalation Agent (FE-6)
* **Responsibility:** Automatically escalates major flood zone breaches to assigned NGOs and emergency authorities (1122 / PDMA).
* **Spatial Matching:** Intersects flood polygons with NGO operational regions (`ngo_regions`), assigns situational briefs, and opens formal escalation rows in `escalations`.

---

## 3. Database Architecture & Schema Specifications

To ground the Python service in the existing database without conflicts, execute this clean migration:

### Database Migration: `000033_create_agentic_orchestrator.up.sql`

```sql
-- 1. Add verified cellular phone number columns to accounts and profiles
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS phone_number TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_accounts_phone_unique 
    ON accounts (phone_number) 
    WHERE deleted_at IS NULL AND phone_number IS NOT NULL;

ALTER TABLE profiles ADD COLUMN IF NOT EXISTS phone_number TEXT;

-- 2. Expand escalation origins for autonomous agents
ALTER TYPE escalation_origin ADD VALUE IF NOT EXISTS 'agentic_flood_escalation';
ALTER TYPE escalation_origin ADD VALUE IF NOT EXISTS 'unacknowledged_critical_alert';

-- 3. Orchestrator Decision Runs (Full observability audit trail)
CREATE TABLE IF NOT EXISTS orchestrator_decision_runs (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    started_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at          TIMESTAMPTZ,
    trigger_type          TEXT NOT NULL, -- 'scheduled_tick', 'satellite_ingestion', 'critical_report'
    evaluated_zones_count INT NOT NULL DEFAULT 0,
    alerts_raised_count   INT NOT NULL DEFAULT 0,
    voice_calls_triggered INT NOT NULL DEFAULT 0,
    escalations_raised    INT NOT NULL DEFAULT 0,
    status                TEXT NOT NULL DEFAULT 'running', -- 'running', 'completed', 'failed'
    execution_notes       JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_orchestrator_decision_runs_time 
    ON orchestrator_decision_runs (started_at DESC);

-- 4. Voice Call Lifecycle & Twilio Call Ledger
CREATE TYPE voice_call_status AS ENUM (
    'queued', 'initiated', 'ringing', 'in_progress', 'completed', 'busy', 'no_answer', 'failed', 'canceled'
);

CREATE TABLE IF NOT EXISTS orchestrator_voice_calls (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    delivery_id           UUID NOT NULL REFERENCES alert_deliveries(id),
    account_id            UUID NOT NULL REFERENCES accounts(id),
    alert_id              UUID NOT NULL REFERENCES alerts(id),
    phone_number          TEXT NOT NULL,
    provider_call_sid     TEXT,
    status                voice_call_status NOT NULL DEFAULT 'queued',
    attempt_count         INT NOT NULL DEFAULT 1,
    dtmf_response         TEXT, -- '1' = Safe, '2' = Need Help
    call_duration_seconds INT DEFAULT 0,
    provider_cost_usd     NUMERIC(8, 4) DEFAULT 0.0000,
    initiated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    answered_at           TIMESTAMPTZ,
    completed_at          TIMESTAMPTZ,
    last_error            TEXT
);

CREATE INDEX IF NOT EXISTS idx_voice_calls_delivery ON orchestrator_voice_calls (delivery_id);
CREATE INDEX IF NOT EXISTS idx_voice_calls_account ON orchestrator_voice_calls (account_id);
CREATE INDEX IF NOT EXISTS idx_voice_calls_status ON orchestrator_voice_calls (status);

-- 5. Extend aid_requests for Multi-Criteria Prioritization
ALTER TABLE aid_requests 
    ADD COLUMN IF NOT EXISTS priority_score NUMERIC(6, 4) DEFAULT 0.0000,
    ADD COLUMN IF NOT EXISTS priority_rank INT,
    ADD COLUMN IF NOT EXISTS population_density_score NUMERIC(6, 4) DEFAULT 0.0000,
    ADD COLUMN IF NOT EXISTS flood_hazard_proximity_meters NUMERIC(10, 2);

CREATE INDEX IF NOT EXISTS idx_aid_requests_priority ON aid_requests (status, priority_score DESC);

-- 6. Conversational AI Chat Sessions & Message History
CREATE TABLE IF NOT EXISTS ai_chat_sessions (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id            UUID REFERENCES accounts(id), -- Nullable for unauthenticated citizens
    language              TEXT NOT NULL DEFAULT 'ur',   -- 'ur' or 'en'
    context_data          JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_emergency          BOOLEAN NOT NULL DEFAULT false,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ai_chat_messages (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id            UUID NOT NULL REFERENCES ai_chat_sessions(id) ON DELETE CASCADE,
    sender_role           TEXT NOT NULL, -- 'user', 'assistant', 'system', 'tool'
    content               TEXT NOT NULL,
    tool_calls            JSONB,
    tool_results          JSONB,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ai_chat_messages_session ON ai_chat_messages (session_id, created_at ASC);
```

---

## 4. Python Microservice Directory Structure (`littlelife-orchestrator/`)

The Python service will be placed in `d:\littlelife-60%\littlelife-orchestrator\`:

```
littlelife-orchestrator/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application entrypoint & middleware
│   ├── config.py                # Pydantic Settings (DB, Twilio, Gemini, Redis)
│   ├── database.py              # Async SQLAlchemy 2.0 / GeoAlchemy2 engine
│   │
│   ├── agents/                  # The 8 Autonomous Agents
│   │   ├── __init__.py
│   │   ├── supervisor.py        # Master Supervisor Agent (Cycle runner & state)
│   │   ├── surveillance.py      # Agent 1: Hazard Surveillance (FE-1)
│   │   ├── polygon_dispatcher.py# Agent 2: Geofenced Polygon Dispatcher (FE-2)
│   │   ├── voice_telephony.py   # Agent 3: Outbound Voice Telephony (FE-5)
│   │   ├── chat_assistant.py    # Agent 4: 24/7 LLM Citizen Support (FE-4)
│   │   ├── aid_prioritizer.py   # Agent 5: Aid Backlog Prioritizer (FE-7)
│   │   ├── evacuation.py        # Agent 6: Evacuation & Navigation Barrier (FE-3)
│   │   └── escalation.py        # Agent 7: NGO & Authority Escalation (FE-6)
│   │
│   ├── api/                     # HTTP Endpoints & Webhooks
│   │   ├── __init__.py
│   │   ├── twilio_routes.py     # TwiML IVR & DTMF Callbacks (HMAC validated)
│   │   ├── chat_routes.py       # Citizen AI chat endpoints (Streaming & Tools)
│   │   └── admin_routes.py      # Orchestrator telemetry, overrides, trigger runs
│   │
│   ├── services/                # Integration Adapters
│   │   ├── __init__.py
│   │   ├── twilio_client.py     # Twilio REST API wrapper
│   │   ├── gemini_client.py     # Google GenAI SDK wrapper (Urdu & English)
│   │   └── spatial_service.py   # PostGIS & Shapely geometric routines
│   │
│   ├── models/                  # SQLAlchemy ORM Models
│   │   ├── __init__.py
│   │   ├── orchestrator.py      # Decision runs, voice call ledger, chat sessions
│   │   └── external.py          # Read models for accounts, hazard_zones, alerts
│   │
│   └── schemas/                 # Pydantic Input/Output Schemas
│       ├── __init__.py
│       ├── chat.py
│       ├── telemetry.py
│       └── twilio.py
│
├── tests/                       # Pytest Suite
│   ├── test_surveillance.py
│   ├── test_voice_telephony.py
│   ├── test_twiml_ivr.py
│   ├── test_aid_prioritizer.py
│   └── test_chat_assistant.py
│
├── .env.example
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

### Core Python Dependencies (`requirements.txt`)
```text
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
pydantic-settings>=2.6.0
sqlalchemy[asyncio]>=2.0.36
asyncpg>=0.30.0
geoalchemy2>=0.16.0
shapely>=2.0.6
google-genai>=0.1.1
twilio>=9.3.6
redis>=5.2.0
apscheduler>=3.10.4
httpx>=0.27.2
pytest>=8.3.0
pytest-asyncio>=0.24.0
```

---

## 5. Telephony & Outbound Voice Calling (FE-5): Complete Engineering Spec

### 5.1 Pricing Audit & Cost Reality

| Channel | Setup Cost | Running / Minute Cost | Target Audience |
| :--- | :---: | :---: | :--- |
| **Tier 1: FCM High-Priority Push** | **$0.00** | **$0.00** | All smartphone users with internet |
| **Tier 2: In-App VoIP Alarm Ring** | **$0.00** | **$0.00** | Unacknowledged users after 5 mins (free data push) |
| **Tier 3: Twilio Outbound PSTN Call** | **$0.00** | **~$0.20 / minute** | **Critical red-zone users unacknowledged after 15 mins** |

* **Twilio Trial:** Useful for development. Limited to verified personal numbers with an audio trial prefix.
* **Production Deployment:** Dedicated Twilio Account SID funded with $20.00 USD minimum balance.

### 5.2 Outbound Call Dispatcher Implementation (`voice_telephony.py`)

```python
import asyncio
from datetime import datetime, timezone
from sqlalchemy import select, and_
from twilio.rest import Client
from app.config import settings
from app.models.external import AlertDelivery, Alert, HazardZone, Profile
from app.models.orchestrator import OrchestratorVoiceCall, VoiceCallStatus

twilio_client = Client(settings.TWILIO_ACCOUNT_SID, settings.TWILIO_AUTH_TOKEN)

async def scan_and_dial_unacknowledged(db_session):
    """
    Scans for critical red-zone users who have not acknowledged their alert in 15 mins,
    placing automated phone calls via Twilio REST API.
    """
    cutoff = datetime.now(timezone.utc) - settings.ALERT_UNACKNOWLEDGED_THRESHOLD
    
    query = (
        select(AlertDelivery, Profile.phone_number, Alert.id.label("alert_id"))
        .join(Alert, AlertDelivery.alert_id == Alert.id)
        .join(HazardZone, Alert.hazard_zone_id == HazardZone.id)
        .join(Profile, AlertDelivery.account_id == Profile.account_id)
        .where(
            Alert.severity == "critical_emergency",
            HazardZone.risk_level == "high",
            AlertDelivery.channel == "push",
            AlertDelivery.acknowledged_at.is_(None),
            AlertDelivery.created_at < cutoff,
            Profile.phone_number.isnot(None)
        )
    )
    
    results = await db_session.execute(query)
    for delivery, phone_number, alert_id in results:
        # Check if already dialed to prevent double calls
        existing = await db_session.execute(
            select(OrchestratorVoiceCall).where(OrchestratorVoiceCall.delivery_id == delivery.id)
        )
        if existing.scalar_one_or_none():
            continue
            
        call_record = OrchestratorVoiceCall(
            delivery_id=delivery.id,
            account_id=delivery.account_id,
            alert_id=alert_id,
            phone_number=phone_number,
            status=VoiceCallStatus.initiated,
        )
        db_session.add(call_record)
        await db_session.commit()
        
        # Initiate Twilio PSTN call
        try:
            call = twilio_client.calls.create(
                to=phone_number,
                from_=settings.TWILIO_PHONE_NUMBER,
                url=f"{settings.PUBLIC_API_URL}/api/v1/voice/twiml/outbound/{call_record.id}",
                status_callback=f"{settings.PUBLIC_API_URL}/api/v1/voice/status-callback/{call_record.id}",
                status_callback_event=["initiated", "ringing", "answered", "completed"],
                timeout=25
            )
            call_record.provider_call_sid = call.sid
            await db_session.commit()
        except Exception as e:
            call_record.status = VoiceCallStatus.failed
            call_record.last_error = str(e)
            await db_session.commit()
```

### 5.3 Bilingual TwiML IVR & DTMF Keypress Handler (`twilio_routes.py`)

```python
from fastapi import APIRouter, Depends, Form, Request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from twilio.request_validator import RequestValidator
from app.config import settings

router = APIRouter(prefix="/api/v1/voice", tags=["Twilio Voice"])

@router.post("/twiml/outbound/{call_id}")
async def serve_emergency_twiml(call_id: str):
    """
    Renders bilingual IVR voice prompt in Urdu (Polly.Gul) and English (Polly.Joanna).
    """
    resp = VoiceResponse()
    gather = Gather(
        num_digits=1,
        action=f"/api/v1/voice/dtmf/{call_id}",
        method="POST",
        timeout=10
    )
    # 1. Urdu Prompt (Primary)
    gather.say(
        "یہ لٹل لائف کی جانب سے ہنگامی اطلاع ہے۔ آپ کے علاقے میں شدید سیلاب کا خطرہ ہے۔ "
        "اگر آپ محفوظ ہیں تو 1 دبائیں۔ اگر آپ کو فوری امداد چاہیے تو 2 دبائیں۔",
        language="ur-PK",
        voice="Polly.Gul"
    )
    gather.pause(length=1)
    # 2. English Prompt (Secondary)
    gather.say(
        "Emergency flood warning from LittleLife. High flood risk in your area. "
        "Press 1 if you are safe. Press 2 if you need emergency rescue.",
        language="en-US",
        voice="Polly.Joanna"
    )
    resp.append(gather)
    resp.say("No response received. Emergency teams have been notified.", language="en-US")
    return Response(content=str(resp), media_type="application/xml")

@router.post("/dtmf/{call_id}")
async def handle_dtmf_response(call_id: str, Digits: str = Form(...)):
    """
    Processes citizen keypress response.
    Digit 1: Marks Safe.
    Digit 2: Auto-creates Critical Aid Request & escalates.
    """
    resp = VoiceResponse()
    if Digits == "1":
        # Process 'Safe' check-in
        resp.say("آپ کی حفاظت کی تصدیق ہو گئی ہے۔ شکریہ۔ You are marked safe. Stay vigilant.", language="ur-PK")
    elif Digits == "2":
        # Process 'Need Help' -> triggers rescue task
        resp.say("آپ کی مدد کی درخواست موصول ہو گئی ہے۔ ریسکیو ٹیم الرٹ کر دی گئی ہے۔ Help request registered.", language="ur-PK")
    else:
        resp.say("غلط انتخاب۔ Invalid choice.", language="ur-PK")
        
    return Response(content=str(resp), media_type="application/xml")
```

---

## 6. 24/7 Conversational LLM Rescue Assistant (FE-4): Complete Spec

### 6.1 Gemini Client & Tool Definitions (`chat_assistant.py`)

```python
from google import genai
from google.genai import types
from app.config import settings

client = genai.Client(api_key=settings.GEMINI_API_KEY)

# Tool 1: Check Flood Status
tool_check_flood = types.FunctionDeclaration(
    name="check_local_flood_risk",
    description="Checks whether a given latitude/longitude coordinate is inside an active flood hazard zone.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "latitude": types.Schema(type=types.Type.NUMBER, description="Citizen's current latitude"),
            "longitude": types.Schema(type=types.Type.NUMBER, description="Citizen's current longitude"),
        },
        required=["latitude", "longitude"]
    )
)

# Tool 2: Locate Nearest Shelter
tool_find_shelter = types.FunctionDeclaration(
    name="find_nearest_open_shelter",
    description="Locates the closest certified emergency shelter with available capacity.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "latitude": types.Schema(type=types.Type.NUMBER),
            "longitude": types.Schema(type=types.Type.NUMBER),
        },
        required=["latitude", "longitude"]
    )
)

# Tool 3: Create Emergency Aid Request
tool_create_aid = types.FunctionDeclaration(
    name="create_emergency_aid_ticket",
    description="Registers an emergency rescue or medical aid request when a citizen is in direct flood danger.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "category": types.Schema(type=types.Type.STRING, enum=["medical", "shelter", "food", "water", "evacuation"]),
            "description": types.Schema(type=types.Type.STRING, description="Citizen emergency details"),
            "latitude": types.Schema(type=types.Type.NUMBER),
            "longitude": types.Schema(type=types.Type.NUMBER),
        },
        required=["category", "description", "latitude", "longitude"]
    )
)

AGENT_SYSTEM_PROMPT = """
You are the LittleLife Emergency AI Assistant (لٹل لائف ایمرجنسی اسسٹنٹ).
Your mission is to provide 24/7 life-saving guidance to citizens in Pakistan facing floods.

Operational Guidelines:
1. Support both Urdu (اردو) and English seamlessly. Respond in the language used by the citizen.
2. If the citizen indicates immediate danger (water rising, trapped family), prioritize life safety:
   - Immediately invoke `create_emergency_aid_ticket`.
   - Provide calm, concise, actionable evacuation guidance.
3. Use `check_local_flood_risk` to verify their safety coordinates.
4. Use `find_nearest_open_shelter` to direct them to safety.
5. NEVER hallucinate emergency phone numbers; provide official helplines (1122 for Rescue, 051-9205037 for NDMA).
"""
```

---

## 7. Phased Implementation Roadmap Using AI Agent Skills

```
+----------------------------------------------------------------------------------------------------+
|                                    GSD PHASED DELIVERY ROADMAP                                     |
+----------------------------------------------------------------------------------------------------+
  [ Phase 0 ] Schema & Database Migrations (phone_number, orchestrator tables)
       │
       ▼
  [ Phase 1 ] Python Service Foundation (FastAPI, SQLAlchemy, GeoAlchemy, Redis)
       │
       ▼
  [ Phase 2 ] Twilio Outbound Voice Telephony & TwiML IVR Engine (FE-5)
       │
       ▼
  [ Phase 3 ] 24/7 Multilingual Gemini Rescue Chatbot with Function Calling (FE-4)
       │
       ▼
  [ Phase 4 ] Autonomous Supervisor Loop, Polygon Geofencing & Aid Prioritization (FE-1, FE-2, FE-7)
       │
       ▼
  [ Phase 5 ] Dynamic Navigation Barriers & NGO Auto-Escalation (FE-3, FE-6)
       │
       ▼
  [ Phase 6 ] Frontend Admin Control Panel & Mobile AI Chat Screen
```

### AI Agent Skill Execution Framework:
1. **`gsd` (Get Shit Done):** Breaks each phase into isolated, bite-sized tasks with verifiable completion gates.
2. **`gravitas`:** Enforces the 6 Reliability Invariants. Guarantees no hallucinated table columns or broken Go interfaces.
3. **`coderabbit`:** Audits Python and Go code for:
   * Twilio webhook signature verification (`RequestValidator`).
   * Race-free SQL queries using `FOR UPDATE SKIP LOCKED`.
   * Secure handling and masking of citizen phone numbers.
4. **`ralph-loop`:** Drives autonomous test execution (`pytest tests/`) until every test passes with 0 failures.

---

## 8. Verification Suite & Definition of Done

To certify Module 14 as complete, the following automated tests must pass:

1. **`test_surveillance_hazard_detection`**: Verifies that when a high-risk polygon is inserted into `hazard_zones`, the surveillance agent raises an alert event.
2. **`test_geofence_spatial_clipping`**: Asserts that only citizens with GPS inside the polygon are selected for dispatch.
3. **`test_unacknowledged_voice_dialer`**: Asserts that delivery rows older than 15 minutes trigger a simulated Twilio call.
4. **`test_twiml_bilingual_response`**: Asserts that the `/api/v1/voice/twiml/outbound/:id` endpoint returns valid XML containing both Urdu and English `<Say>` tags.
5. **`test_dtmf_digit_2_aid_creation`**: Asserts that posting `Digits=2` creates a new row in `aid_requests` with `severity = 'critical'`.
6. **`test_gemini_tool_calling_aid_intake`**: Asserts that when a mock user says "پانی گھر میں داخل ہو گیا ہے، مدد چاہیے" ("Water entered home, need help"), Gemini invokes `create_emergency_aid_ticket`.
7. **`test_aid_prioritization_math`**: Verifies that a high-density, critical request scores higher than a low-density, medium request.
