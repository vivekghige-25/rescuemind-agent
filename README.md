# RescueMind — The Disaster Resource Coordinator

> **One intelligent coordination layer for disaster response.**

During floods, earthquakes, and other emergencies, different organizations (municipal teams, Red Cross, NDRF, NGOs, local volunteers) hold fragmented, conflicting, or outdated information. **RescueMind** unifies those feeds into one live coordination layer with zero external Python dependencies.

## Key Capabilities

1. **Tracks Shelter Capacity & Available Supplies**
   - Unified registry of shelters and depots across organizations (occupied/open beds, occupancy %, feature tags, supply inventories).
   - **Multi-Org Conflict Reconciliation:** Blends incoming reports from different orgs using recency decay and source reliability weighting, flagging >15% occupancy or >25% supply conflicts.
2. **Matches Requests with Nearby Resources**
   - Uses Haversine geodesic distance + multi-factor scoring (proximity, coverage, source confidence, medical-wing capability bonus).
   - Supports **multi-source split fulfillment** while preserving a 15% buffer for a shelter's own occupants on critical consumables.
3. **Identifies Underserved Locations**
   - Computes a 0–100 **Gap & Isolation Index** per zone combining verified demand pressure, distance to nearest open shelter, population vulnerability, local shelter saturation, and hours since last delivery.
4. **Coordinates Verified Requests Between Response Teams**
   - Cross-org **duplicate request detection** (same normalized resource within 1.5 km in the same zone).
   - Verification gate (`UNVERIFIED` → `VERIFIED` / `REJECTED` / `DUPLICATE`).
   - Atomic inventory reservation, capability-matched team assignment, ETA calculation factoring road/access difficulty, lifecycle tracking (`DISPATCHED` → `DELIVERED`), and audit logging.
5. **Unified Situation Reports (SITREP) & Natural-Language Console**
   - Ask plain-English questions or run commands like `underserved`, `shelters`, `conflicts`, `match REQ-101`, `verify REQ-105`, `dispatch REQ-101`, `teams`, or `sitrep`.
   - Optionally set `GEMINI_API_KEY` for open-ended LLM Q&A over the live operational state (works 100% offline without any API key).

## Quick Start

```bash
# 1. Automated end-to-end coordination demo
python disaster_agent.py --demo

# 2. Interactive CLI coordinator
python disaster_agent.py

# 3. Live Web Command Center + REST API
python disaster_agent.py --web --port 8080

# 4. Generate a unified Markdown SITREP
python disaster_agent.py --sitrep

# 5. Export unified JSON state
python disaster_agent.py --export state.json
```

You can also open **`rescuemind_dashboard.html`** directly in any browser for an immediate interactive local preview (no server required).

## Files

- `disaster_agent.py` — Complete RescueMind coordination engine, demo scenario, natural-language CLI, SITREP generator, and zero-dependency HTTP/REST server.
- `rescuemind_dashboard.html` — Dark-mode Command Center UI with live SVG zone map, shelter capacity bars, underserved alerts, request verification/match/dispatch controls, and agent console.
- `README.md` — Usage guide and architecture overview.

## REST API (in `--web` mode)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/state` | `GET` | Full unified coordination snapshot |
| `/api/sitrep` | `GET` | Markdown Situation Report |
| `/api/match/{REQ-ID}` | `GET` | Preview optimal multi-source match plan |
| `/api/ask` | `POST` | Natural-language query/command (`{"query": "..."}`) |
| `/api/verify` | `POST` | Verify or reject a request (`{"request_id": "...", "approve": true}`) |
| `/api/dispatch` | `POST` | Dispatch a team for a verified request (`{"request_id": "..."}`) |
| `/api/complete` | `POST` | Mark an order delivered (`{"order_id": "..."}`) |
| `/api/request` | `POST` | Submit a new resource request (runs cross-org dedup check) |
