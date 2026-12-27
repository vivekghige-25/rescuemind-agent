#!/usr/bin/env python3
"""
RescueMind — The Disaster Resource Coordinator
==============================================
One intelligent coordination layer for multi-organization disaster response.

Core Capabilities:
  1. Tracks shelter capacity and available supplies across organizations.
  2. Reconciles conflicting / stale reports from different orgs into one truth layer.
  3. Matches verified requests with nearby resources using Haversine distance
     and multi-factor urgency scoring (supports multi-source split fulfillment).
  4. Identifies underserved locations using a composite Gap & Isolation Score.
  5. Coordinates verified requests between response teams (dedup, atomic inventory
     reservation, dispatch orders, lifecycle tracking, and audit logging).
  6. Provides a natural-language Coordinator Agent interface (`ask`), interactive CLI,
     SITREP report generator, and optional zero-dependency web dashboard server (`--web`).

Usage:
  python disaster_agent.py              # Launch interactive CLI command center
  python disaster_agent.py --demo       # Run a full automated coordination demo
  python disaster_agent.py --web        # Launch web dashboard + API at http://127.0.0.1:8080
  python disaster_agent.py --sitrep     # Print unified Markdown Situation Report
  python disaster_agent.py --export out.json  # Export unified coordination state

Optional LLM enhancement:
  Set GEMINI_API_KEY in the environment to enhance natural-language Q&A summaries.
  Works 100% offline with zero external packages required.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import http.server
import json
import math
import os
import re
import socketserver
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two coordinates in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def normalize_resource(name: str) -> str:
    """Normalize resource labels across organizations (e.g. 'drinking water' -> 'water_liters')."""
    s = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "water": "water_liters",
        "drinking_water": "water_liters",
        "potable_water": "water_liters",
        "water_l": "water_liters",
        "food": "food_kits",
        "ration": "food_kits",
        "rations": "food_kits",
        "meals": "food_kits",
        "food_pack": "food_kits",
        "food_packs": "food_kits",
        "medical": "medical_kits",
        "medicine": "medical_kits",
        "meds": "medical_kits",
        "first_aid": "medical_kits",
        "trauma_kits": "medical_kits",
        "blanket": "blankets",
        "blankets": "blankets",
        "tent": "tents",
        "tents": "tents",
        "generator": "generators",
        "generators": "generators",
        "power": "generators",
        "boat": "rescue_boats",
        "boats": "rescue_boats",
        "rescue_boat": "rescue_boats",
        "shelter": "shelter_beds",
        "bed": "shelter_beds",
        "beds": "shelter_beds",
        "evacuation": "shelter_beds",
    }
    return aliases.get(s, s)


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------

class VerificationStatus(str, enum.Enum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    DUPLICATE = "DUPLICATE"
    REJECTED = "REJECTED"


class RequestStatus(str, enum.Enum):
    OPEN = "OPEN"
    PARTIALLY_MATCHED = "PARTIALLY_MATCHED"
    DISPATCHED = "DISPATCHED"
    IN_TRANSIT = "IN_TRANSIT"
    FULFILLED = "FULFILLED"
    CANCELLED = "CANCELLED"


class Urgency(str, enum.Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def weight(self) -> float:
        return {
            Urgency.CRITICAL: 4.0,
            Urgency.HIGH: 3.0,
            Urgency.MEDIUM: 2.0,
            Urgency.LOW: 1.0,
        }[self]


class TeamStatus(str, enum.Enum):
    AVAILABLE = "AVAILABLE"
    ASSIGNED = "ASSIGNED"
    EN_ROUTE = "EN_ROUTE"
    ON_SITE = "ON_SITE"
    OFFLINE = "OFFLINE"


@dataclass
class Location:
    name: str
    zone: str
    lat: float
    lon: float
    population_affected: int = 0
    vulnerability_index: float = 0.5  # 0.0 (low) to 1.0 (very high: elderly/infants/isolated)
    access_difficulty: float = 0.3    # 0.0 (open roads) to 1.0 (flooded/collapsed)
    last_delivery_hours_ago: float = 0.0


@dataclass
class Shelter:
    id: str
    name: str
    zone: str
    org: str
    lat: float
    lon: float
    total_capacity: int
    occupied: int
    supplies: Dict[str, int] = field(default_factory=dict)
    features: List[str] = field(default_factory=list)  # e.g., ["medical_wing", "accessible", "solar"]
    status: str = "OPEN"  # OPEN, FULL, DAMAGED, STANDBY
    last_updated: str = field(default_factory=lambda: iso(utc_now()))
    confidence: float = 0.9

    @property
    def available_beds(self) -> int:
        if self.status != "OPEN":
            return 0
        return max(0, self.total_capacity - self.occupied)

    @property
    def occupancy_pct(self) -> float:
        if self.total_capacity <= 0:
            return 100.0
        return round((self.occupied / self.total_capacity) * 100.0, 1)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["available_beds"] = self.available_beds
        d["occupancy_pct"] = self.occupancy_pct
        return d


@dataclass
class OrgReport:
    """Raw incoming report from an organization (may conflict with another org's report)."""
    id: str
    shelter_id: str
    source_org: str
    reported_occupied: Optional[int] = None
    reported_supplies: Dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: iso(utc_now()))
    reliability: float = 0.85  # org source trust weight (0-1)
    note: str = ""


@dataclass
class ResourceRequest:
    id: str
    zone: str
    location_name: str
    lat: float
    lon: float
    resource_type: str  # normalized key, e.g. 'water_liters', 'medical_kits', 'shelter_beds'
    quantity: int
    urgency: Urgency
    source_org: str
    description: str
    verification: VerificationStatus = VerificationStatus.UNVERIFIED
    status: RequestStatus = RequestStatus.OPEN
    quantity_allocated: int = 0
    created_at: str = field(default_factory=lambda: iso(utc_now()))
    verified_by: Optional[str] = None
    duplicate_of: Optional[str] = None
    vulnerable_count: int = 0
    contact: str = ""

    @property
    def remaining(self) -> int:
        return max(0, self.quantity - self.quantity_allocated)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["verification"] = self.verification.value
        d["status"] = self.status.value
        d["urgency"] = self.urgency.value
        d["remaining"] = self.remaining
        return d


@dataclass
class ResponseTeam:
    id: str
    name: str
    org: str
    lat: float
    lon: float
    capabilities: List[str]  # e.g., ["medical", "transport", "water_rescue", "logistics"]
    vehicle_type: str
    capacity_units: int
    speed_kmh: float = 35.0
    status: TeamStatus = TeamStatus.AVAILABLE
    active_order_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class Allocation:
    source_shelter_id: str
    source_shelter_name: str
    source_org: str
    resource_type: str
    quantity: int
    distance_km: float
    score: float


@dataclass
class CoordinationOrder:
    id: str
    request_id: str
    team_id: str
    team_name: str
    team_org: str
    target_zone: str
    target_location: str
    resource_type: str
    allocations: List[Allocation]
    total_quantity: int
    eta_minutes: int
    status: str = "DISPATCHED"  # DISPATCHED, IN_TRANSIT, DELIVERED, CANCELLED
    created_at: str = field(default_factory=lambda: iso(utc_now()))
    instructions: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        return d


@dataclass
class AuditEvent:
    timestamp: str
    actor: str
    event_type: str
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# RescueMind Coordination Engine
# ---------------------------------------------------------------------------

class RescueMindAgent:
    """
    One intelligent coordination layer unifying shelters, supplies, org reports,
    resource requests, underserved zone analytics, and response teams.
    """

    def __init__(self) -> None:
        self.shelters: Dict[str, Shelter] = {}
        self.locations: Dict[str, Location] = {}
        self.requests: Dict[str, ResourceRequest] = {}
        self.teams: Dict[str, ResponseTeam] = {}
        self.orders: Dict[str, CoordinationOrder] = {}
        self.reports: List[OrgReport] = []
        self.audit_log: List[AuditEvent] = []
        self.conflicts_resolved: List[Dict[str, Any]] = []
        self._counters = {"req": 100, "ord": 500, "rep": 900, "shl": 10}
        self._lock = threading.RLock()

    # --- Audit ---

    def _log(self, actor: str, event_type: str, summary: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.audit_log.append(
            AuditEvent(
                timestamp=iso(utc_now()),
                actor=actor,
                event_type=event_type,
                summary=summary,
                details=details or {},
            )
        )

    def _next_id(self, prefix: str, key: str) -> str:
        self._counters[key] += 1
        return f"{prefix}-{self._counters[key]}"

    # --- Registry Operations ---

    def register_location(self, loc: Location) -> None:
        with self._lock:
            self.locations[loc.zone] = loc

    def register_shelter(self, shelter: Shelter) -> None:
        with self._lock:
            shelter.supplies = {normalize_resource(k): v for k, v in shelter.supplies.items()}
            self.shelters[shelter.id] = shelter
            self._log(
                shelter.org,
                "SHELTER_REGISTERED",
                f"Registered {shelter.name} ({shelter.id}) in {shelter.zone}: "
                f"{shelter.available_beds}/{shelter.total_capacity} beds open",
            )

    def register_team(self, team: ResponseTeam) -> None:
        with self._lock:
            self.teams[team.id] = team
            self._log(team.org, "TEAM_REGISTERED", f"Team {team.name} ({team.id}) online [{team.vehicle_type}]")

    def update_shelter_status(
        self,
        shelter_id: str,
        occupied: Optional[int] = None,
        supply_deltas: Optional[Dict[str, int]] = None,
        status: Optional[str] = None,
        actor: str = "RescueMind",
    ) -> Shelter:
        with self._lock:
            if shelter_id not in self.shelters:
                raise KeyError(f"Unknown shelter: {shelter_id}")
            sh = self.shelters[shelter_id]
            if occupied is not None:
                sh.occupied = max(0, min(sh.total_capacity, occupied))
            if supply_deltas:
                for k, delta in supply_deltas.items():
                    nk = normalize_resource(k)
                    sh.supplies[nk] = max(0, sh.supplies.get(nk, 0) + delta)
            if status:
                sh.status = status.upper()
            elif sh.occupied >= sh.total_capacity and sh.status == "OPEN":
                sh.status = "FULL"
            elif sh.occupied < sh.total_capacity and sh.status == "FULL":
                sh.status = "OPEN"
            sh.last_updated = iso(utc_now())
            self._log(
                actor,
                "SHELTER_UPDATED",
                f"Updated {sh.name}: {sh.available_beds} beds free ({sh.occupancy_pct}% full), status={sh.status}",
            )
            return sh

    # --- Multi-Org Data Reconciliation ---

    def ingest_org_report(self, report: OrgReport) -> Dict[str, Any]:
        """
        Ingests a field report from an organization and reconciles it with the
        current unified state using recency + source reliability weighting.
        Flags significant conflicts (>15% variance) for coordinator visibility.
        """
        with self._lock:
            if report.shelter_id not in self.shelters:
                raise KeyError(f"Unknown shelter: {report.shelter_id}")
            report.reported_supplies = {normalize_resource(k): v for k, v in report.reported_supplies.items()}
            self.reports.append(report)
            sh = self.shelters[report.shelter_id]

            now = utc_now()
            rep_age_h = max(0.0, (now - parse_iso(report.timestamp)).total_seconds() / 3600.0)
            cur_age_h = max(0.0, (now - parse_iso(sh.last_updated)).total_seconds() / 3600.0)

            rep_weight = report.reliability * math.exp(-0.25 * rep_age_h)
            cur_weight = sh.confidence * math.exp(-0.25 * cur_age_h)
            total_w = rep_weight + cur_weight
            alpha = rep_weight / total_w if total_w > 0 else 0.5

            conflict_notes: List[str] = []

            if report.reported_occupied is not None:
                diff = abs(report.reported_occupied - sh.occupied)
                if diff >= max(10, int(0.15 * sh.total_capacity)):
                    conflict_notes.append(
                        f"Occupancy conflict: current={sh.occupied} ({sh.org}) vs "
                        f"reported={report.reported_occupied} ({report.source_org})"
                    )
                blended = round((1 - alpha) * sh.occupied + alpha * report.reported_occupied)
                sh.occupied = max(0, min(sh.total_capacity, blended))
                if sh.occupied >= sh.total_capacity:
                    sh.status = "FULL"
                elif sh.status == "FULL":
                    sh.status = "OPEN"

            for res, qty in report.reported_supplies.items():
                cur_qty = sh.supplies.get(res, 0)
                if cur_qty > 0 and abs(qty - cur_qty) / max(cur_qty, 1) > 0.25:
                    conflict_notes.append(
                        f"{res} conflict: current={cur_qty} vs reported={qty} ({report.source_org})"
                    )
                sh.supplies[res] = max(0, round((1 - alpha) * cur_qty + alpha * qty))

            sh.confidence = round(min(0.99, max(sh.confidence, report.reliability) * 0.9 + 0.08), 2)
            if rep_age_h <= cur_age_h:
                sh.last_updated = report.timestamp

            result = {
                "shelter_id": sh.id,
                "shelter_name": sh.name,
                "source_org": report.source_org,
                "blend_weight_new": round(alpha, 2),
                "reconciled_available_beds": sh.available_beds,
                "reconciled_confidence": sh.confidence,
                "conflicts_detected": conflict_notes,
            }
            if conflict_notes:
                self.conflicts_resolved.append({"timestamp": iso(now), **result})
                self._log(
                    "RescueMind-Reconciler",
                    "CONFLICT_RESOLVED",
                    f"Reconciled conflicting report for {sh.name} from {report.source_org}",
                    result,
                )
            else:
                self._log(
                    report.source_org,
                    "REPORT_INGESTED",
                    f"Synced report for {sh.name} (weight={alpha:.2f}, conf={sh.confidence})",
                )
            return result

    # --- Request Intake, Deduplication & Verification ---

    def submit_request(
        self,
        zone: str,
        location_name: str,
        lat: float,
        lon: float,
        resource_type: str,
        quantity: int,
        urgency: str | Urgency,
        source_org: str,
        description: str,
        vulnerable_count: int = 0,
        verified: bool = False,
        verified_by: Optional[str] = None,
        contact: str = "",
        req_id: Optional[str] = None,
    ) -> Tuple[ResourceRequest, Optional[str]]:
        """
        Adds a resource request and checks for probable duplicates across organizations
        (same normalized resource, within 1.5 km, still open/active).
        """
        with self._lock:
            norm_res = normalize_resource(resource_type)
            urg = urgency if isinstance(urgency, Urgency) else Urgency(urgency.upper())
            rid = req_id or self._next_id("REQ", "req")

            # Duplicate check across orgs
            dup_of: Optional[str] = None
            for existing in self.requests.values():
                if existing.status in (RequestStatus.FULFILLED, RequestStatus.CANCELLED):
                    continue
                if existing.verification in (VerificationStatus.DUPLICATE, VerificationStatus.REJECTED):
                    continue
                if existing.resource_type == norm_res:
                    dist = haversine_km(lat, lon, existing.lat, existing.lon)
                    if dist <= 1.5 and existing.zone == zone:
                        dup_of = existing.id
                        break

            req = ResourceRequest(
                id=rid,
                zone=zone,
                location_name=location_name,
                lat=lat,
                lon=lon,
                resource_type=norm_res,
                quantity=quantity,
                urgency=urg,
                source_org=source_org,
                description=description,
                verification=(
                    VerificationStatus.DUPLICATE if dup_of
                    else (VerificationStatus.VERIFIED if verified else VerificationStatus.UNVERIFIED)
                ),
                verified_by=verified_by if verified else None,
                duplicate_of=dup_of,
                vulnerable_count=vulnerable_count,
                contact=contact,
            )
            self.requests[req.id] = req

            if dup_of:
                self._log(
                    "RescueMind-Dedup",
                    "DUPLICATE_FLAGGED",
                    f"{req.id} ({source_org}) flagged as likely duplicate of {dup_of} in {zone} for {norm_res}",
                )
            else:
                self._log(
                    source_org,
                    "REQUEST_SUBMITTED",
                    f"{req.id}: {urgency if isinstance(urgency, str) else urg.value} request for "
                    f"{quantity} {norm_res} in {zone} ({req.verification.value})",
                )
            return req, dup_of

    def verify_request(self, request_id: str, verifier: str, approve: bool = True, note: str = "") -> ResourceRequest:
        with self._lock:
            if request_id not in self.requests:
                raise KeyError(f"Unknown request: {request_id}")
            req = self.requests[request_id]
            req.verification = VerificationStatus.VERIFIED if approve else VerificationStatus.REJECTED
            req.verified_by = verifier
            if not approve:
                req.status = RequestStatus.CANCELLED
            self._log(
                verifier,
                "REQUEST_VERIFIED" if approve else "REQUEST_REJECTED",
                f"{req.id} marked {req.verification.value} by {verifier}" + (f" ({note})" if note else ""),
            )
            return req

    # --- Matching Engine ---

    def match_request(self, request_id: str, max_sources: int = 3) -> Dict[str, Any]:
        """
        Finds the best nearby shelter/supply sources for a request using a multi-factor
        coordination score balancing proximity, availability, shelter confidence, and
        urgency. Supports multi-source split fulfillment.
        """
        with self._lock:
            if request_id not in self.requests:
                raise KeyError(f"Unknown request: {request_id}")
            req = self.requests[request_id]
            needed = req.remaining
            if needed <= 0:
                return {"request_id": req.id, "status": "ALREADY_FULFILLED", "allocations": [], "unfilled": 0}

            candidates: List[Tuple[float, Shelter, int, float]] = []
            for sh in self.shelters.values():
                if sh.status in ("DAMAGED",):
                    continue
                if req.resource_type == "shelter_beds":
                    available = sh.available_beds
                else:
                    available = sh.supplies.get(req.resource_type, 0)
                if available <= 0:
                    continue

                dist = haversine_km(req.lat, req.lon, sh.lat, sh.lon)
                # Keep reasonable reserve buffer for shelter's own occupants (20% min) for critical consumables
                usable = available
                if req.resource_type in ("water_liters", "food_kits", "medical_kits") and sh.occupied > 0:
                    usable = max(0, int(available * 0.85))
                if usable <= 0:
                    continue

                proximity_score = 1.0 / (1.0 + dist / 8.0)
                coverage_score = min(1.0, usable / max(1, needed))
                confidence_score = sh.confidence
                # Bonus if shelter has medical wing for medical requests
                bonus = 0.12 if (req.resource_type == "medical_kits" and "medical_wing" in sh.features) else 0.0
                score = round(
                    (0.50 * proximity_score + 0.30 * coverage_score + 0.20 * confidence_score + bonus) * 100,
                    1,
                )
                candidates.append((score, sh, usable, dist))

            candidates.sort(key=lambda x: x[0], reverse=True)

            allocations: List[Allocation] = []
            remaining = needed
            for score, sh, usable, dist in candidates[:max_sources]:
                if remaining <= 0:
                    break
                take = min(remaining, usable)
                allocations.append(
                    Allocation(
                        source_shelter_id=sh.id,
                        source_shelter_name=sh.name,
                        source_org=sh.org,
                        resource_type=req.resource_type,
                        quantity=take,
                        distance_km=dist,
                        score=score,
                    )
                )
                remaining -= take

            # Suggest best available response team
            recommended_team = self._select_best_team(req, allocations)

            return {
                "request_id": req.id,
                "zone": req.zone,
                "resource_type": req.resource_type,
                "requested_remaining": needed,
                "matched_quantity": needed - remaining,
                "unfilled": remaining,
                "verification": req.verification.value,
                "allocations": [dataclasses.asdict(a) for a in allocations],
                "recommended_team": recommended_team.to_dict() if recommended_team else None,
            }

    def _select_best_team(
        self,
        req: ResourceRequest,
        allocations: List[Allocation],
    ) -> Optional[ResponseTeam]:
        """Selects the closest available team with matching capability."""
        needed_cap = {
            "medical_kits": "medical",
            "rescue_boats": "water_rescue",
            "shelter_beds": "evacuation",
        }.get(req.resource_type, "logistics")

        anchor_lat, anchor_lon = req.lat, req.lon
        if allocations:
            first_sh = self.shelters.get(allocations[0].source_shelter_id)
            if first_sh:
                anchor_lat, anchor_lon = first_sh.lat, first_sh.lon

        best: Optional[Tuple[float, ResponseTeam]] = None
        for t in self.teams.values():
            if t.status != TeamStatus.AVAILABLE:
                continue
            dist = haversine_km(t.lat, t.lon, anchor_lat, anchor_lon)
            cap_match = 25.0 if needed_cap in t.capabilities else (10.0 if "logistics" in t.capabilities else 0.0)
            score = cap_match + 40.0 / (1.0 + dist / 6.0)
            if best is None or score > best[0]:
                best = (score, t)
        return best[1] if best else None

    # --- Dispatch & Coordination ---

    def dispatch_request(
        self,
        request_id: str,
        team_id: Optional[str] = None,
        actor: str = "RescueMind-Coordinator",
        allow_unverified: bool = False,
    ) -> CoordinationOrder:
        """
        Atomically reserves matched inventory, assigns a response team, creates a
        CoordinationOrder, and updates request & audit state.
        Only VERIFIED requests may be dispatched by default.
        """
        with self._lock:
            if request_id not in self.requests:
                raise KeyError(f"Unknown request: {request_id}")
            req = self.requests[request_id]
            if not allow_unverified and req.verification != VerificationStatus.VERIFIED:
                raise ValueError(
                    f"Request {req.id} is {req.verification.value}. "
                    "Verify the request before dispatching across response teams."
                )

            plan = self.match_request(request_id)
            if plan["matched_quantity"] <= 0:
                raise ValueError(f"No available resources found for {req.id} ({req.resource_type}).")

            # Choose team
            if team_id:
                if team_id not in self.teams:
                    raise KeyError(f"Unknown team: {team_id}")
                team = self.teams[team_id]
                if team.status != TeamStatus.AVAILABLE:
                    raise ValueError(f"Team {team.id} is currently {team.status.value}.")
            else:
                rec = plan["recommended_team"]
                if not rec:
                    raise ValueError("No available response teams for dispatch.")
                team = self.teams[rec["id"]]

            allocs: List[Allocation] = []
            max_dist = 0.0
            for a_dict in plan["allocations"]:
                alloc = Allocation(**a_dict)
                sh = self.shelters[alloc.source_shelter_id]
                if req.resource_type == "shelter_beds":
                    sh.occupied = min(sh.total_capacity, sh.occupied + alloc.quantity)
                    if sh.occupied >= sh.total_capacity:
                        sh.status = "FULL"
                else:
                    sh.supplies[req.resource_type] = max(0, sh.supplies.get(req.resource_type, 0) - alloc.quantity)
                sh.last_updated = iso(utc_now())
                max_dist = max(max_dist, alloc.distance_km)
                allocs.append(alloc)

            # Calculate realistic ETA factoring in zone access difficulty
            loc = self.locations.get(req.zone)
            access_penalty = 1.0 + (loc.access_difficulty if loc else 0.25)
            team_to_source = haversine_km(team.lat, team.lon, self.shelters[allocs[0].source_shelter_id].lat, self.shelters[allocs[0].source_shelter_id].lon)
            total_km = team_to_source + max_dist
            eta_min = max(8, int(round((total_km / max(10.0, team.speed_kmh)) * 60 * access_penalty)))

            order_id = self._next_id("ORD", "ord")
            sources_str = ", ".join(f"{a.quantity} from {a.source_shelter_name} ({a.source_org})" for a in allocs)
            instructions = (
                f"Team {team.name} [{team.org}]: Collect {sources_str}. "
                f"Deliver {plan['matched_quantity']} {req.resource_type} to {req.location_name} ({req.zone}). "
                f"Est. ETA: {eta_min} min."
            )
            order = CoordinationOrder(
                id=order_id,
                request_id=req.id,
                team_id=team.id,
                team_name=team.name,
                team_org=team.org,
                target_zone=req.zone,
                target_location=req.location_name,
                resource_type=req.resource_type,
                allocations=allocs,
                total_quantity=plan["matched_quantity"],
                eta_minutes=eta_min,
                status="DISPATCHED",
                instructions=instructions,
            )
            self.orders[order.id] = order

            req.quantity_allocated += plan["matched_quantity"]
            req.status = RequestStatus.DISPATCHED if req.remaining == 0 else RequestStatus.PARTIALLY_MATCHED
            team.status = TeamStatus.ASSIGNED
            team.active_order_id = order.id

            self._log(
                actor,
                "ORDER_DISPATCHED",
                f"Dispatched {order.id}: {team.name} ({team.org}) → {req.zone} "
                f"[{order.total_quantity} {req.resource_type}, ETA {eta_min}m]",
                {"order_id": order.id, "request_id": req.id, "unfilled": plan["unfilled"]},
            )
            return order

    def complete_order(self, order_id: str, actor: str = "Field-Ops") -> CoordinationOrder:
        with self._lock:
            if order_id not in self.orders:
                raise KeyError(f"Unknown order: {order_id}")
            order = self.orders[order_id]
            order.status = "DELIVERED"
            req = self.requests.get(order.request_id)
            if req and req.remaining == 0:
                req.status = RequestStatus.FULFILLED
            team = self.teams.get(order.team_id)
            if team:
                team.status = TeamStatus.AVAILABLE
                team.active_order_id = None
                if req:
                    team.lat, team.lon = req.lat, req.lon
            loc = self.locations.get(order.target_zone)
            if loc:
                loc.last_delivery_hours_ago = 0.0
            self._log(
                actor,
                "ORDER_DELIVERED",
                f"Order {order.id} delivered {order.total_quantity} {order.resource_type} to {order.target_zone}",
            )
            return order

    # --- Underserved Location Detection ---

    def identify_underserved_locations(self) -> List[Dict[str, Any]]:
        """
        Scores every zone on a 0–100 Gap & Isolation Index combining:
          - Unfulfilled demand severity (verified & high-urgency weighted)
          - Distance to nearest open shelter with available beds
          - Time since last supply delivery
          - Population vulnerability & access difficulty
          - Local shelter saturation (occupancy %)
        """
        with self._lock:
            results: List[Dict[str, Any]] = []
            for zone, loc in self.locations.items():
                zone_reqs = [
                    r for r in self.requests.values()
                    if r.zone == zone and r.status not in (RequestStatus.FULFILLED, RequestStatus.CANCELLED)
                    and r.verification != VerificationStatus.DUPLICATE
                ]
                verified_open = [r for r in zone_reqs if r.verification == VerificationStatus.VERIFIED]
                unverified_open = [r for r in zone_reqs if r.verification == VerificationStatus.UNVERIFIED]

                demand_pressure = sum(r.urgency.weight * (1.0 + min(2.0, r.remaining / 200.0)) for r in verified_open)
                demand_pressure += 0.4 * sum(r.urgency.weight for r in unverified_open)
                demand_norm = min(1.0, demand_pressure / 12.0)

                # Nearest open shelter with beds
                open_shelters = [s for s in self.shelters.values() if s.available_beds > 0]
                if open_shelters:
                    nearest_dist = min(haversine_km(loc.lat, loc.lon, s.lat, s.lon) for s in open_shelters)
                else:
                    nearest_dist = 50.0
                dist_norm = min(1.0, nearest_dist / 15.0)

                # Local shelter saturation
                local_shelters = [s for s in self.shelters.values() if s.zone == zone]
                if local_shelters:
                    tot_cap = sum(s.total_capacity for s in local_shelters)
                    tot_occ = sum(s.occupied for s in local_shelters)
                    local_sat = (tot_occ / tot_cap) if tot_cap > 0 else 1.0
                else:
                    local_sat = 1.0  # No shelter at all in this zone!

                time_norm = min(1.0, loc.last_delivery_hours_ago / 24.0)

                gap_score = round(
                    100.0 * (
                        0.32 * demand_norm
                        + 0.20 * dist_norm
                        + 0.18 * loc.vulnerability_index
                        + 0.15 * local_sat
                        + 0.15 * time_norm
                    ),
                    1,
                )

                level = "CRITICAL" if gap_score >= 65 else ("ELEVATED" if gap_score >= 42 else "STABLE")

                reasons: List[str] = []
                if not local_shelters:
                    reasons.append("No active shelter inside zone")
                elif local_sat >= 0.85:
                    reasons.append(f"Local shelters {local_sat*100:.0f}% full")
                if nearest_dist >= 6.0:
                    reasons.append(f"Nearest open shelter {nearest_dist:.1f} km away")
                if loc.last_delivery_hours_ago >= 10:
                    reasons.append(f"No delivery in {loc.last_delivery_hours_ago:.0f}h")
                if verified_open:
                    types = sorted({r.resource_type for r in verified_open})
                    reasons.append(f"{len(verified_open)} verified open request(s): {', '.join(types)}")
                if unverified_open:
                    reasons.append(f"{len(unverified_open)} unverified report(s) awaiting triage")

                recommendation = self._recommend_action(zone, loc, local_shelters, verified_open, unverified_open)
                results.append({
                    "zone": zone,
                    "location_name": loc.name,
                    "gap_score": gap_score,
                    "risk_level": level,
                    "population_affected": loc.population_affected,
                    "vulnerability_index": loc.vulnerability_index,
                    "nearest_open_shelter_km": nearest_dist,
                    "local_shelter_saturation_pct": round(local_sat * 100, 1),
                    "hours_since_last_delivery": loc.last_delivery_hours_ago,
                    "verified_open_requests": len(verified_open),
                    "unverified_open_requests": len(unverified_open),
                    "reasons": reasons,
                    "recommended_action": recommendation,
                })

            results.sort(key=lambda x: x["gap_score"], reverse=True)
            return results

    def _recommend_action(
        self,
        zone: str,
        loc: Location,
        local_shelters: List[Shelter],
        verified_open: List[ResourceRequest],
        unverified_open: List[ResourceRequest],
    ) -> str:
        if verified_open:
            top = sorted(verified_open, key=lambda r: r.urgency.weight, reverse=True)[0]
            return f"Prioritize dispatch for {top.id} ({top.remaining} {top.resource_type}) to {zone}."
        if unverified_open:
            return f"Fast-track verification for {unverified_open[0].id} in {zone} to unblock team dispatch."
        if not local_shelters:
            return f"Deploy mobile pop-up shelter unit & supply cache to {zone}."
        if loc.last_delivery_hours_ago >= 12:
            return f"Schedule preventive resupply convoy to {zone}."
        return "Maintain monitoring; capacity within safe threshold."

    # --- Overview & Situation Report (SITREP) ---

    def get_overview(self) -> Dict[str, Any]:
        with self._lock:
            total_cap = sum(s.total_capacity for s in self.shelters.values())
            total_occ = sum(s.occupied for s in self.shelters.values())
            total_free = sum(s.available_beds for s in self.shelters.values())
            supplies_total: Dict[str, int] = {}
            for s in self.shelters.values():
                for k, v in s.supplies.items():
                    supplies_total[k] = supplies_total.get(k, 0) + v

            orgs = sorted(
                {s.org for s in self.shelters.values()}
                | {t.org for t in self.teams.values()}
                | {r.source_org for r in self.requests.values()}
            )
            underserved = self.identify_underserved_locations()
            return {
                "timestamp": iso(utc_now()),
                "organizations_connected": orgs,
                "shelters": {
                    "count": len(self.shelters),
                    "total_capacity": total_cap,
                    "occupied": total_occ,
                    "available_beds": total_free,
                    "occupancy_pct": round((total_occ / total_cap) * 100, 1) if total_cap else 0.0,
                },
                "supplies_total": dict(sorted(supplies_total.items())),
                "requests": {
                    "total": len(self.requests),
                    "verified_open": sum(
                        1 for r in self.requests.values()
                        if r.verification == VerificationStatus.VERIFIED
                        and r.status not in (RequestStatus.FULFILLED, RequestStatus.CANCELLED)
                    ),
                    "unverified": sum(
                        1 for r in self.requests.values()
                        if r.verification == VerificationStatus.UNVERIFIED
                        and r.status != RequestStatus.CANCELLED
                    ),
                    "duplicates_caught": sum(
                        1 for r in self.requests.values()
                        if r.verification == VerificationStatus.DUPLICATE
                    ),
                    "fulfilled": sum(1 for r in self.requests.values() if r.status == RequestStatus.FULFILLED),
                },
                "teams": {
                    "total": len(self.teams),
                    "available": sum(1 for t in self.teams.values() if t.status == TeamStatus.AVAILABLE),
                    "active": sum(1 for t in self.teams.values() if t.status in (TeamStatus.ASSIGNED, TeamStatus.EN_ROUTE, TeamStatus.ON_SITE)),
                },
                "active_orders": sum(1 for o in self.orders.values() if o.status in ("DISPATCHED", "IN_TRANSIT")),
                "conflicts_reconciled": len(self.conflicts_resolved),
                "top_underserved_zones": underserved[:3],
            }

    def generate_sitrep_markdown(self) -> str:
        ov = self.get_overview()
        underserved = self.identify_underserved_locations()
        lines = [
            f"# RescueMind Unified Situation Report (SITREP)",
            f"**Generated:** {ov['timestamp']}  ",
            f"**Connected Organizations:** {', '.join(ov['organizations_connected'])}",
            "",
            "## 1. Shelter & Supply Snapshot",
            f"- **Shelters:** {ov['shelters']['count']} active | "
            f"**Beds:** {ov['shelters']['occupied']}/{ov['shelters']['total_capacity']} occupied "
            f"({ov['shelters']['occupancy_pct']}%) | **{ov['shelters']['available_beds']} open**",
            "- **Pooled Supplies Across Organizations:**",
        ]
        for k, v in ov["supplies_total"].items():
            lines.append(f"  - `{k}`: **{v:,}**")

        lines += [
            "",
            "## 2. Underserved Location Alerts",
            "| Zone | Gap Score | Risk | Nearest Shelter | Saturation | Last Delivery | Recommended Action |",
            "|------|-----------|------|-----------------|------------|---------------|--------------------|",
        ]
        for u in underserved:
            lines.append(
                f"| {u['zone']} ({u['location_name']}) | **{u['gap_score']}** | {u['risk_level']} | "
                f"{u['nearest_open_shelter_km']} km | {u['local_shelter_saturation_pct']}% | "
                f"{u['hours_since_last_delivery']}h ago | {u['recommended_action']} |"
            )

        lines += [
            "",
            "## 3. Requests & Cross-Org Verification",
            f"- Verified Open: **{ov['requests']['verified_open']}** | "
            f"Unverified Queue: **{ov['requests']['unverified']}** | "
            f"Duplicates Prevented: **{ov['requests']['duplicates_caught']}** | "
            f"Fulfilled: **{ov['requests']['fulfilled']}**",
            f"- Conflicting Org Reports Reconciled: **{ov['conflicts_reconciled']}**",
            "",
            "## 4. Active Response Team Orders",
        ]
        if not self.orders:
            lines.append("_No dispatch orders issued yet._")
        else:
            for o in self.orders.values():
                lines.append(f"- **{o.id}** [{o.status}] — {o.instructions}")
        lines.append("")
        return "\n".join(lines)

    # --- Natural Language Coordinator Interface ---

    def ask(self, query: str) -> str:
        """
        Natural-language agent command router. Understands questions & actions
        about shelters, supplies, underserved zones, matching, verification,
        dispatches, duplicates, and SITREPs.
        """
        q = query.strip()
        ql = q.lower()

        # Check explicit commands with IDs
        req_match = re.search(r"\b(req-\d+)\b", ql)
        ord_match = re.search(r"\b(ord-\d+)\b", ql)

        if any(w in ql for w in ["sitrep", "situation report", "briefing", "export report"]):
            return self.generate_sitrep_markdown()

        if ("dispatch" in ql or "send team" in ql or "assign" in ql) and req_match:
            rid = req_match.group(1).upper()
            try:
                order = self.dispatch_request(rid)
                return f"DISPATCHED {order.id}\n{order.instructions}"
            except Exception as e:
                return f"Could not dispatch {rid}: {e}"

        if ("verify" in ql or "approve" in ql) and req_match:
            rid = req_match.group(1).upper()
            try:
                req = self.verify_request(rid, verifier="Coordinator-CLI", approve=True)
                plan = self.match_request(rid)
                return (
                    f"VERIFIED {req.id} ({req.zone} — {req.quantity} {req.resource_type}).\n"
                    f"Top match ready: {plan['matched_quantity']}/{req.remaining} units from "
                    f"{len(plan['allocations'])} source(s). Run `dispatch {req.id}` to deploy."
                )
            except Exception as e:
                return f"Could not verify {rid}: {e}"

        if ("deliver" in ql or "complete" in ql) and ord_match:
            oid = ord_match.group(1).upper()
            try:
                order = self.complete_order(oid)
                return f"Order {order.id} marked DELIVERED to {order.target_zone}. Team {order.team_name} is now AVAILABLE."
            except Exception as e:
                return f"Could not complete {oid}: {e}"

        if ("match" in ql or "find resource" in ql or "nearest" in ql) and req_match:
            rid = req_match.group(1).upper()
            try:
                plan = self.match_request(rid)
                lines = [
                    f"Match Plan for {rid} ({plan['zone']} — {plan['requested_remaining']} {plan['resource_type']}, "
                    f"status={plan['verification']}):"
                ]
                for a in plan["allocations"]:
                    lines.append(
                        f"  • {a['quantity']} units from {a['source_shelter_name']} [{a['source_org']}] "
                        f"({a['distance_km']} km, score {a['score']})"
                    )
                if plan["unfilled"] > 0:
                    lines.append(f"  ! Unfilled deficit: {plan['unfilled']} units")
                if plan["recommended_team"]:
                    rt = plan["recommended_team"]
                    lines.append(f"  → Recommended team: {rt['name']} ({rt['id']}, {rt['org']})")
                return "\n".join(lines)
            except Exception as e:
                return f"Could not match {rid}: {e}"

        if any(w in ql for w in ["underserved", "gap", "priority", "worst", "neglected", "critical zone"]):
            zones = self.identify_underserved_locations()
            lines = ["Top Underserved Zones (Gap & Isolation Index):"]
            for u in zones:
                lines.append(
                    f"  • [{u['risk_level']}] {u['zone']} ({u['location_name']}) — Gap {u['gap_score']}/100 | "
                    f"Nearest open shelter {u['nearest_open_shelter_km']} km | {u['recommended_action']}"
                )
            return "\n".join(lines)

        if any(w in ql for w in ["shelter", "bed", "capacity", "occupancy"]):
            lines = ["Shelter Capacity Across Organizations:"]
            for s in sorted(self.shelters.values(), key=lambda x: x.available_beds, reverse=True):
                lines.append(
                    f"  • {s.id} {s.name} [{s.org}] ({s.zone}) — "
                    f"{s.available_beds} open / {s.total_capacity} total ({s.occupancy_pct}% full) [{s.status}]"
                )
            return "\n".join(lines)

        if any(w in ql for w in ["team", "dispatch", "order", "unit"]):
            lines = ["Response Teams:"]
            for t in self.teams.values():
                lines.append(
                    f"  • {t.id} {t.name} [{t.org}] — {t.status.value} | caps={','.join(t.capabilities)}"
                )
            if self.orders:
                lines.append("Coordination Orders:")
                for o in self.orders.values():
                    lines.append(f"  • {o.id} [{o.status}] {o.instructions}")
            return "\n".join(lines)

        if any(w in ql for w in ["conflict", "duplicate", "reconcil"]):
            dups = [r for r in self.requests.values() if r.verification == VerificationStatus.DUPLICATE]
            lines = [f"Duplicates Prevented: {len(dups)}"]
            for d in dups:
                lines.append(f"  • {d.id} ({d.source_org}) flagged duplicate of {d.duplicate_of} in {d.zone}")
            lines.append(f"Org Data Conflicts Reconciled: {len(self.conflicts_resolved)}")
            for c in self.conflicts_resolved:
                lines.append(f"  • {c['shelter_name']} ({c['source_org']}): {'; '.join(c['conflicts_detected'])}")
            return "\n".join(lines)

        # Optional Gemini API fallback for open-ended reasoning
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            return self._ask_gemini(q, api_key)

        # Default concise operational summary
        ov = self.get_overview()
        top_z = ov["top_underserved_zones"][0] if ov["top_underserved_zones"] else None
        return (
            f"RescueMind Status — {ov['shelters']['available_beds']} open beds across {ov['shelters']['count']} shelters "
            f"({len(ov['organizations_connected'])} orgs connected).\n"
            f"Requests: {ov['requests']['verified_open']} verified open, {ov['requests']['unverified']} unverified, "
            f"{ov['requests']['duplicates_caught']} duplicates prevented.\n"
            f"Teams: {ov['teams']['available']}/{ov['teams']['total']} available | "
            f"Active Orders: {ov['active_orders']} | Conflicts Reconciled: {ov['conflicts_reconciled']}.\n"
            + (f"Highest-risk underserved zone: {top_z['zone']} (Gap {top_z['gap_score']}/100) — {top_z['recommended_action']}\n" if top_z else "")
            + "Try: `underserved`, `shelters`, `teams`, `conflicts`, `match REQ-101`, `verify REQ-104`, `dispatch REQ-101`, or `sitrep`."
        )

    def _ask_gemini(self, question: str, api_key: str) -> str:
        context = json.dumps(self.export_state(), indent=2)[:12000]
        prompt = (
            "You are RescueMind, an AI disaster resource coordinator. "
            "Answer concisely using only the live operational state below.\n\n"
            f"STATE:\n{context}\n\nQUESTION: {question}"
        )
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            return f"LLM summary unavailable ({exc}). Use built-in commands like `sitrep`, `underserved`, or `match REQ-101`."

    def export_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "overview": self.get_overview(),
                "locations": [dataclasses.asdict(l) for l in self.locations.values()],
                "shelters": [s.to_dict() for s in self.shelters.values()],
                "requests": [r.to_dict() for r in self.requests.values()],
                "teams": [t.to_dict() for t in self.teams.values()],
                "orders": [o.to_dict() for o in self.orders.values()],
                "underserved": self.identify_underserved_locations(),
                "conflicts_resolved": self.conflicts_resolved,
                "audit_log": [dataclasses.asdict(e) for e in self.audit_log[-40:]],
            }


# ---------------------------------------------------------------------------
# Realistic Multi-Org Disaster Seed Scenario
# ---------------------------------------------------------------------------

def build_demo_agent() -> RescueMindAgent:
    """Builds RescueMind loaded with a realistic flood & aftershock coordination scenario."""
    agent = RescueMindAgent()
    now = utc_now()

    # Affected zones (Metro River Basin flood scenario)
    zones = [
        Location("Central Civic Core", "Zone-A", 12.9716, 77.5946, population_affected=4200, vulnerability_index=0.35, access_difficulty=0.15, last_delivery_hours_ago=2.5),
        Location("East River Flats", "Zone-B", 12.9810, 77.6610, population_affected=6800, vulnerability_index=0.82, access_difficulty=0.65, last_delivery_hours_ago=16.0),
        Location("Old Mill Lowlands", "Zone-C", 12.9120, 77.5420, population_affected=3900, vulnerability_index=0.78, access_difficulty=0.75, last_delivery_hours_ago=21.0),
        Location("North Ridge Heights", "Zone-D", 13.0350, 77.5970, population_affected=2100, vulnerability_index=0.40, access_difficulty=0.20, last_delivery_hours_ago=4.0),
        Location("South Canal Colony", "Zone-E", 12.8890, 77.6240, population_affected=5400, vulnerability_index=0.88, access_difficulty=0.80, last_delivery_hours_ago=19.5),
    ]
    for loc in zones:
        agent.register_location(loc)

    # Shelters & depots operated by DIFFERENT organizations
    shelters = [
        Shelter(
            id="SHL-01", name="City Stadium Relief Hub", zone="Zone-A", org="Municipal Relief",
            lat=12.9752, lon=77.5990, total_capacity=800, occupied=540,
            supplies={"water_liters": 4200, "food_kits": 1200, "blankets": 900, "medical_kits": 180, "tents": 60, "generators": 4},
            features=["accessible", "medical_wing", "solar"],
            last_updated=iso(now - timedelta(minutes=25)), confidence=0.92,
        ),
        Shelter(
            id="SHL-02", name="St. Jude Medical Camp", zone="Zone-D", org="Red Cross",
            lat=13.0285, lon=77.6025, total_capacity=350, occupied=210,
            supplies={"water_liters": 1800, "food_kits": 600, "medical_kits": 340, "blankets": 450, "generators": 3},
            features=["medical_wing", "infant_care", "accessible"],
            last_updated=iso(now - timedelta(minutes=15)), confidence=0.96,
        ),
        Shelter(
            id="SHL-03", name="Eastside High School", zone="Zone-B", org="NGO Alliance",
            lat=12.9795, lon=77.6520, total_capacity=400, occupied=385,
            supplies={"water_liters": 320, "food_kits": 110, "blankets": 80, "medical_kits": 18},
            features=["solar"],
            last_updated=iso(now - timedelta(hours=3)), confidence=0.72,
        ),
        Shelter(
            id="SHL-04", name="Riverfront Logistics Depot", zone="Zone-A", org="NDRF",
            lat=12.9610, lon=77.6110, total_capacity=200, occupied=40,
            supplies={"water_liters": 9000, "food_kits": 2800, "blankets": 1500, "medical_kits": 260, "rescue_boats": 6, "generators": 8, "tents": 140},
            features=["heavy_logistics", "boat_launch"],
            last_updated=iso(now - timedelta(minutes=10)), confidence=0.98,
        ),
        Shelter(
            id="SHL-05", name="South Community Hall", zone="Zone-E", org="Local Volunteers",
            lat=12.8940, lon=77.6190, total_capacity=180, occupied=176,
            supplies={"water_liters": 90, "food_kits": 45, "blankets": 20, "medical_kits": 4},
            features=[],
            last_updated=iso(now - timedelta(hours=5)), confidence=0.65,
        ),
    ]
    for s in shelters:
        agent.register_shelter(s)

    # Response teams across organizations
    teams = [
        ResponseTeam("TM-01", "Alpha Logistics Convoy", "NDRF", 12.9630, 77.6120, ["logistics", "transport", "evacuation"], "Heavy Truck", 2000, 38.0),
        ResponseTeam("TM-02", "Rapid Med-Unit 4", "Red Cross", 13.0250, 77.6000, ["medical", "transport"], "Ambulance Van", 500, 44.0),
        ResponseTeam("TM-03", "AquaRescue Squad", "NDRF", 12.9680, 77.6200, ["water_rescue", "evacuation", "logistics"], "Amphibious Boat Rig", 800, 28.0),
        ResponseTeam("TM-04", "Civic Relief Runners", "NGO Alliance", 12.9760, 77.5950, ["logistics", "evacuation"], "Utility Van", 900, 35.0),
    ]
    for t in teams:
        agent.register_team(t)

    # Simulate incoming conflicting report from another org for SHL-03
    agent.ingest_org_report(
        OrgReport(
            id="REP-901",
            shelter_id="SHL-03",
            source_org="Municipal Relief",
            reported_occupied=398,
            reported_supplies={"water_liters": 180, "food_kits": 80},
            timestamp=iso(now - timedelta(minutes=8)),
            reliability=0.90,
            note="Evening headcount confirms Eastside High School is nearly full and water is low.",
        )
    )

    # Requests from multiple orgs (including one duplicate and one unverified)
    agent.submit_request(
        req_id="REQ-101", zone="Zone-B", location_name="East River Flats Ward 7",
        lat=12.9822, lon=77.6635, resource_type="water_liters", quantity=2500,
        urgency="CRITICAL", source_org="NGO Alliance",
        description="Flooded pipeline cut drinking water for 1,200 displaced residents.",
        vulnerable_count=260, verified=True, verified_by="Municipal-Ops",
    )
    agent.submit_request(
        req_id="REQ-102", zone="Zone-E", location_name="South Canal Clinic & Homes",
        lat=12.8885, lon=77.6255, resource_type="medical_kits", quantity=120,
        urgency="CRITICAL", source_org="Local Volunteers",
        description="Insulin, wound dressings, and waterborne illness kits urgently needed.",
        vulnerable_count=95, verified=True, verified_by="Red Cross",
    )
    agent.submit_request(
        req_id="REQ-103", zone="Zone-C", location_name="Old Mill Bridge Crossing",
        lat=12.9110, lon=77.5415, resource_type="rescue_boats", quantity=2,
        urgency="HIGH", source_org="Municipal Relief",
        description="Rising river level trapped 45 families across collapsed footbridge.",
        vulnerable_count=140, verified=True, verified_by="NDRF",
    )
    agent.submit_request(
        req_id="REQ-104", zone="Zone-B", location_name="East River Flats School Annex",
        lat=12.9818, lon=77.6620, resource_type="water", quantity=2200,
        urgency="HIGH", source_org="Local Volunteers",
        description="Duplicate call for drinking water at East River Flats.",
        vulnerable_count=210, verified=False,
    )
    agent.submit_request(
        req_id="REQ-105", zone="Zone-C", location_name="Old Mill South Terrace",
        lat=12.9145, lon=77.5450, resource_type="food_kits", quantity=450,
        urgency="HIGH", source_org="Local Volunteers",
        description="Unverified social media report of stranded seniors needing rations.",
        vulnerable_count=80, verified=False,
    )
    agent.submit_request(
        req_id="REQ-106", zone="Zone-E", location_name="South Canal Shelter Overflow",
        lat=12.8935, lon=77.6210, resource_type="shelter_beds", quantity=80,
        urgency="HIGH", source_org="NGO Alliance",
        description="Overflow families needing accessible shelter transfer.",
        vulnerable_count=55, verified=True, verified_by="Municipal-Ops",
    )

    return agent


# ---------------------------------------------------------------------------
# Web Dashboard Server (Zero-Dependency)
# ---------------------------------------------------------------------------

def run_web_server(agent: RescueMindAgent, host: str = "0.0.0.0", port: int = 8080) -> None:
    dashboard_path = Path(__file__).parent / "rescuemind_dashboard.html"

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, code: int = 200) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if dashboard_path.exists():
                    html = dashboard_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                else:
                    self._send_json({"message": "RescueMind API active. Dashboard file missing."}, 200)
                return
            if parsed.path == "/api/state":
                self._send_json(agent.export_state())
                return
            if parsed.path == "/api/sitrep":
                raw = agent.generate_sitrep_markdown().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path.startswith("/api/match/"):
                rid = parsed.path.split("/")[-1].upper()
                try:
                    self._send_json(agent.match_request(rid))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return
            self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_body()
                if parsed.path == "/api/ask":
                    reply = agent.ask(body.get("query", ""))
                    self._send_json({"reply": reply})
                    return
                if parsed.path == "/api/verify":
                    req = agent.verify_request(
                        body["request_id"],
                        verifier=body.get("verifier", "Command-Center"),
                        approve=body.get("approve", True),
                    )
                    self._send_json(req.to_dict())
                    return
                if parsed.path == "/api/dispatch":
                    order = agent.dispatch_request(body["request_id"], team_id=body.get("team_id"))
                    self._send_json(order.to_dict())
                    return
                if parsed.path == "/api/complete":
                    order = agent.complete_order(body["order_id"])
                    self._send_json(order.to_dict())
                    return
                if parsed.path == "/api/request":
                    req, dup = agent.submit_request(
                        zone=body["zone"],
                        location_name=body["location_name"],
                        lat=float(body["lat"]),
                        lon=float(body["lon"]),
                        resource_type=body["resource_type"],
                        quantity=int(body["quantity"]),
                        urgency=body.get("urgency", "HIGH"),
                        source_org=body.get("source_org", "Field Unit"),
                        description=body.get("description", ""),
                        verified=bool(body.get("verified", False)),
                        verified_by="Command-Center" if body.get("verified") else None,
                    )
                    self._send_json({"request": req.to_dict(), "duplicate_of": dup})
                    return
                self._send_json({"error": "Not found"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)

        def log_message(self, format: str, *args: Any) -> None:  # keep console clean
            return

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((host, port), Handler) as httpd:
        print(f"RescueMind Command Center running at http://{host}:{port}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down RescueMind server.")


# ---------------------------------------------------------------------------
# CLI & Demo Entrypoint
# ---------------------------------------------------------------------------

def run_demo(agent: RescueMindAgent) -> None:
    print("=" * 72)
    print("  RESCUEMIND — INTELLIGENT DISASTER RESOURCE COORDINATOR (DEMO)")
    print("=" * 72)
    print("\n[1] CROSS-ORGANIZATION RECONCILIATION & DUPLICATE DETECTION")
    print(agent.ask("conflicts"))

    print("\n[2] UNDERSERVED LOCATIONS (GAP & ISOLATION INDEX)")
    print(agent.ask("underserved"))

    print("\n[3] MATCHING CRITICAL VERIFIED REQUEST (REQ-101)")
    print(agent.ask("match REQ-101"))

    print("\n[4] DISPATCHING RESPONSE TEAMS FOR VERIFIED REQUESTS")
    print(agent.ask("dispatch REQ-101"))
    print(agent.ask("dispatch REQ-102"))

    print("\n[5] VERIFYING & DISPATCHING UNVERIFIED REPORT (REQ-105)")
    print(agent.ask("verify REQ-105"))
    print(agent.ask("dispatch REQ-105"))

    print("\n[6] UNIFIED SITUATION REPORT (SITREP)")
    print(agent.generate_sitrep_markdown())


def run_cli(agent: RescueMindAgent) -> None:
    print("RescueMind — The Disaster Resource Coordinator")
    print("Type natural-language commands (e.g. `underserved`, `shelters`, `match REQ-101`,")
    print("`verify REQ-105`, `dispatch REQ-101`, `conflicts`, `teams`, `sitrep`, `quit`).\n")
    while True:
        try:
            user_input = input("RescueMind> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RescueMind.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Exiting RescueMind.")
            break
        print(agent.ask(user_input))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="RescueMind — Disaster Resource Coordinator AI Agent")
    parser.add_argument("--demo", action="store_true", help="Run automated end-to-end coordination demo")
    parser.add_argument("--web", action="store_true", help="Start live web dashboard + REST API")
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "0.0.0.0"), help="Host for --web mode (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")), help="Port for --web mode (default: $PORT or 8080)")
    parser.add_argument("--sitrep", action="store_true", help="Print unified Markdown SITREP and exit")
    parser.add_argument("--export", type=str, default="", help="Export unified JSON state to file path")
    args = parser.parse_args()

    agent = build_demo_agent()

    if args.export:
        Path(args.export).write_text(json.dumps(agent.export_state(), indent=2), encoding="utf-8")
        print(f"Exported RescueMind state to {args.export}")
        return
    if args.sitrep:
        print(agent.generate_sitrep_markdown())
        return
    if args.demo:
        run_demo(agent)
        return
    if args.web:
        run_web_server(agent, host=args.host, port=args.port)
        return
    run_cli(agent)


if __name__ == "__main__":
    main()
