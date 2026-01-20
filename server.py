from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple

import math
import statistics
import numpy as np
from sklearn.ensemble import IsolationForest

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import re

def normalize_merchant(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def merchant_bucket(location: str) -> str:
    loc = normalize_merchant(location)

    coffee = ["coffee", "starbucks", "tim hortons", "cafe"]
    fast_food = ["mcdonald", "burger", "pizza", "subway", "kfc", "taco", "skip", "uber eats", "doordash"]
    groceries = ["grocery", "superstore", "walmart", "costco", "save-on", "foods"]
    gas = ["gas", "shell", "esso", "petro", "chevron"]
    rent = ["rent", "landlord"]
    utilities = ["utility", "internet", "phone", "electric", "water"]
    travel = ["flight", "air", "hotel", "booking"]
    electronics = ["electronics", "best buy", "apple", "amazon"]
    payroll = ["paycheque", "payroll", "salary"]

    def has_any(keywords):
        return any(k in loc for k in keywords)

    if has_any(payroll): return "payroll"
    if has_any(rent): return "rent"
    if has_any(utilities): return "utilities"
    if has_any(travel): return "travel"
    if has_any(electronics): return "electronics"
    if has_any(gas): return "gas"
    if has_any(groceries): return "groceries"
    if has_any(coffee): return "coffee"
    if has_any(fast_food): return "fast_food"
    return "other"

# -----------------------------
# Models
# -----------------------------
@dataclass
class Transaction:
    id: str
    amount: float
    date: datetime
    location: str
    account: str

@dataclass
class Assessment:
    assessment_id: str
    transaction_id: str
    risk_score: float
    label: str
    recommended_action: str
    reasons: str
    model_version: str
    created_at: datetime


# -----------------------------
# CSV Store
# -----------------------------
class CSVStore:
    def __init__(self):
        self.tx_path = "transactions.csv"
        self.assess_path = "assessments.csv"
        self.feedback_path = "feedback.csv"
        self._ensure_files()

    def _ensure_files(self):
        if not os.path.exists(self.tx_path):
            with open(self.tx_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["id", "amount", "date_iso", "location", "account"])

        if not os.path.exists(self.assess_path):
            with open(self.assess_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "assessment_id", "transaction_id", "risk_score", "label",
                    "recommended_action", "reasons", "model_version", "created_at_iso"
                ])

        if not os.path.exists(self.feedback_path):
            with open(self.feedback_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["transaction_id", "is_fraud", "note", "created_at_iso"])

    def _id(self, prefix: str) -> str:
        return f"{prefix}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

    # ---- transactions ----
    def add_transaction(self, amount: float, date: datetime, location: str, account: str) -> Transaction:
        tx = Transaction(self._id("tx"), float(amount), date, location.strip(), account.strip())
        with open(self.tx_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([tx.id, f"{tx.amount:.2f}", tx.date.isoformat(), tx.location, tx.account])
        return tx

    def list_transactions(self) -> List[Transaction]:
        out: List[Transaction] = []
        with open(self.tx_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                out.append(Transaction(
                    id=row["id"],
                    amount=float(row["amount"]),
                    date=datetime.fromisoformat(row["date_iso"]),
                    location=row["location"],
                    account=row["account"],
                ))
        out.sort(key=lambda t: t.date)
        return out

    # ---- assessments ----
    def append_assessment(self, tx_id: str, risk: float, label: str, action: str, reasons: List[str], model_version: str) -> Assessment:
        a = Assessment(
            assessment_id=self._id("asmt"),
            transaction_id=tx_id,
            risk_score=float(risk),
            label=label,
            recommended_action=action,
            reasons=" | ".join(reasons),
            model_version=model_version,
            created_at=datetime.now()
        )
        with open(self.assess_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                a.assessment_id,
                a.transaction_id,
                f"{a.risk_score:.4f}",
                a.label,
                a.recommended_action,
                a.reasons,
                a.model_version,
                a.created_at.isoformat(),
            ])
        return a

    def latest_assessments_map(self) -> Dict[str, Assessment]:
        latest: Dict[str, Assessment] = {}
        with open(self.assess_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                a = Assessment(
                    assessment_id=row["assessment_id"],
                    transaction_id=row["transaction_id"],
                    risk_score=float(row["risk_score"]),
                    label=row["label"],
                    recommended_action=row["recommended_action"],
                    reasons=row["reasons"],
                    model_version=row["model_version"],
                    created_at=datetime.fromisoformat(row["created_at_iso"]),
                )
                prev = latest.get(a.transaction_id)
                if (prev is None) or (a.created_at > prev.created_at):
                    latest[a.transaction_id] = a
        return latest

    # ---- feedback ----
    def set_feedback(self, tx_id: str, is_fraud: bool, note: str = ""):
        with open(self.feedback_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([tx_id, "1" if is_fraud else "0", note, datetime.now().isoformat()])

    def latest_feedback_map(self) -> Dict[str, Dict[str, Any]]:
        latest: Dict[str, Dict[str, Any]] = {}
        with open(self.feedback_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                tx_id = row["transaction_id"]
                entry = {
                    "is_fraud": row["is_fraud"] == "1",
                    "note": row["note"],
                    "created_at": datetime.fromisoformat(row["created_at_iso"]),
                }
                prev = latest.get(tx_id)
                if (prev is None) or (entry["created_at"] > prev["created_at"]):
                    latest[tx_id] = entry
        return latest


# -----------------------------
# Fraud Agent
# -----------------------------
class FeatureBuilder:
    def build(self, tx: Transaction, past: List[Transaction]) -> Dict[str, Any]:
        amounts = [abs(t.amount) for t in past]
        acct_amounts = [abs(t.amount) for t in past if t.account == tx.account]

        def mean(xs): return statistics.mean(xs) if xs else 0.0
        def stdev(xs): return statistics.pstdev(xs) if len(xs) >= 2 else 0.0

        mag = abs(tx.amount)
        mean_all, std_all = mean(amounts), stdev(amounts)
        mean_acct, std_acct = mean(acct_amounts), stdev(acct_amounts)

        z_all = (mag - mean_all) / (std_all + 1e-6) if std_all > 0 else (1.0 if mag > mean_all and mean_all > 0 else 0.0)
        z_acct = (mag - mean_acct) / (std_acct + 1e-6) if std_acct > 0 else (1.0 if mag > mean_acct and mean_acct > 0 else 0.0)

        seen_locations = {t.location.lower().strip() for t in past}
        new_location = (tx.location.lower().strip() not in seen_locations) if past else True

        hour = tx.date.hour
        hours = [t.date.hour for t in past]
        hour_rate = (hours.count(hour) / len(hours)) if hours else 0.0

        is_round = (abs(tx.amount) * 100) % 100 == 0

        return {
            "mag": float(mag),
            "z_all": float(z_all),
            "z_acct": float(z_acct),
            "new_location": bool(new_location),
            "hour": int(hour),
            "hour_rate": float(hour_rate),
            "is_round": bool(is_round),
            "location": tx.location,
            "amount": tx.amount,
        }


class FraudAgent:
    MODEL_VERSION = "v1_rules_velocity_iforest"

    def __init__(self):
        self.fb = FeatureBuilder()
        self.iforest: Optional[IsolationForest] = None

    def _vec(self, f: Dict[str, Any]) -> np.ndarray:
        return np.array([
            f["mag"], f["z_all"], f["z_acct"],
            1.0 if f["new_location"] else 0.0,
            f["hour"], f["hour_rate"],
            1.0 if f["is_round"] else 0.0,
        ], dtype=float)

    def fit(self, txs_sorted: List[Transaction]):
        if len(txs_sorted) < 30:
            self.iforest = None
            return

        feats = []
        for i, tx in enumerate(txs_sorted):
            past = txs_sorted[:i]
            feats.append(self.fb.build(tx, past))

        X = np.vstack([self._vec(f) for f in feats])
        self.iforest = IsolationForest(n_estimators=200, contamination=0.06, random_state=42)
        self.iforest.fit(X)

    def assess_one(self, tx: Transaction, past: List[Transaction], recent_window_min: int = 30) -> Tuple[float, str, str, List[str]]:
        f = self.fb.build(tx, past)
        reasons = []
        scores = []

        # Rules (upgraded)
        BUCKET_MAX = {
            "coffee": 100,
            "fast_food": 150,
            "gas": 250,
            "groceries": 800,
            "utilities": 800,
            "electronics": 5000,
            "travel": 7000,
            "rent": 10000,
            "payroll": 20000,
            "other": 10000,
        }

        rule_score = 0.0
        mag = float(f["mag"])
        loc = str(f["location"])
        bucket = merchant_bucket(loc)
        bucket_max = BUCKET_MAX.get(bucket, 10000)

        # 1) Absolute sanity: very large amounts are almost always suspicious
        if mag >= 5000:
            rule_score = max(rule_score, 0.95)
            reasons.append("Very large transaction amount (>= $5,000).")

        # 2) Merchant plausibility: coffee/lunch should never be $10k
        if mag > bucket_max:
            rule_score = max(rule_score, 0.90)
            reasons.append(f"Amount is implausible for merchant type ({bucket}).")

        # 3) Your original history-based rules (slightly stronger)
        if f["z_acct"] >= 3.0:
            rule_score += 0.45; reasons.append("Unusually large for this account.")
        elif f["z_all"] >= 3.0:
            rule_score += 0.30; reasons.append("Unusually large vs your overall history.")

        if f["new_location"]:
            rule_score += 0.20; reasons.append("New location/merchant not seen before.")

        if f["hour_rate"] < 0.03:
            rule_score += 0.15; reasons.append("Unusual hour compared to your history.")

        if f["is_round"] and mag >= 500:
            rule_score += 0.10; reasons.append("Large round-number amount.")

        rule_score = float(min(1.0, rule_score))
        scores.append(("rules", rule_score))



        # Velocity
        window = timedelta(minutes=recent_window_min)
        start = tx.date - window
        recent = [t for t in past if start <= t.date < tx.date]
        velocity_score = 0.0
        if len(recent) >= 6:
            velocity_score += 0.35; reasons.append(f"High activity: {len(recent)} tx in {recent_window_min} min.")
        elif len(recent) >= 4:
            velocity_score += 0.20; reasons.append(f"Elevated activity: {len(recent)} tx in {recent_window_min} min.")
        velocity_score = min(1.0, velocity_score)
        scores.append(("velocity", velocity_score))

        # Anomaly model (optional)
        anomaly_score = 0.0
        if self.iforest is not None:
            normality = float(self.iforest.decision_function(self._vec(f).reshape(1, -1))[0])
            anomaly_score = 1 / (1 + math.exp(6 * normality))
            if anomaly_score >= 0.75:
                reasons.append("Highly anomalous vs your history (model).")
            elif anomaly_score >= 0.55:
                reasons.append("Somewhat unusual vs your history (model).")
            scores.append(("anomaly_model", float(anomaly_score)))

        # Weighted fusion
        w = {"rules": 0.45, "velocity": 0.25, "anomaly_model": 0.30}
        total_w = sum(w.get(k, 0.0) for k, _ in scores) or 1.0
        risk = sum(w.get(k, 0.0) * s for k, s in scores) / total_w
        risk = float(max(0.0, min(1.0, risk)))

        if risk >= 0.75:
            label, action = "high", "hold"
        elif risk >= 0.45:
            label, action = "medium", "flag"
        else:
            label, action = "low", "allow"

        # de-dup reasons
        reasons = list(dict.fromkeys(reasons))
        return risk, label, action, reasons


# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI()
store = CSVStore()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # lock down later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TxIn(BaseModel):
    amount: float
    date_iso: str
    location: str
    account: str

class FeedbackIn(BaseModel):
    transaction_id: str
    is_fraud: bool
    note: str = ""

class RetroIn(BaseModel):
    since_days: int = 365
    all: bool = False



def run_assessment_for(tx: Transaction) -> Assessment:
    txs = store.list_transactions()
    txs.sort(key=lambda t: t.date)

    agent = FraudAgent()
    agent.fit(txs)  # fit on entire history (simple refresh)

    # past transactions = everything earlier than tx time (stable retro-check)
    past = [t for t in txs if t.date < tx.date]
    risk, label, action, reasons = agent.assess_one(tx, past)

    return store.append_assessment(
        tx_id=tx.id,
        risk=risk,
        label=label,
        action=action,
        reasons=reasons,
        model_version=FraudAgent.MODEL_VERSION,
    )


@app.post("/transactions")
def add_transaction(tx: TxIn):
    dt = datetime.fromisoformat(tx.date_iso)
    new_tx = store.add_transaction(tx.amount, dt, tx.location, tx.account)
    asmt = run_assessment_for(new_tx)
    return {
        "transaction": {
            "id": new_tx.id,
            "amount": new_tx.amount,
            "date_iso": new_tx.date.isoformat(),
            "location": new_tx.location,
            "account": new_tx.account,
        },
        "assessment": {
            "risk_score": asmt.risk_score,
            "label": asmt.label,
            "recommended_action": asmt.recommended_action,
            "reasons": asmt.reasons.split(" | ") if asmt.reasons else [],
            "model_version": asmt.model_version,
            "created_at_iso": asmt.created_at.isoformat(),
        }
    }

@app.get("/transactions")
def list_transactions():
    txs = store.list_transactions()
    latest_asmt = store.latest_assessments_map()

    out = []
    for tx in sorted(txs, key=lambda t: t.date, reverse=True):
        a = latest_asmt.get(tx.id)
        risk = None
        if a:
            risk = {
                "risk_score": a.risk_score,
                "label": a.label,
                "recommended_action": a.recommended_action,
                "reasons": a.reasons.split(" | ") if a.reasons else [],
                "model_version": a.model_version,
                "created_at_iso": a.created_at.isoformat(),
            }

        out.append({
            "id": tx.id,
            "amount": tx.amount,
            "date_iso": tx.date.isoformat(),
            "location": tx.location,
            "account": tx.account,
            "risk": risk
        })

    return {"transactions": out}


@app.get("/flagged")
def flagged(min_label: str = "medium"):
    # label order
    order = {"low": 0, "medium": 1, "high": 2}
    min_v = order.get(min_label, 1)

    txs = store.list_transactions()
    latest_asmt = store.latest_assessments_map()
    latest_fb = store.latest_feedback_map()

    out = []
    for tx in txs:
        a = latest_asmt.get(tx.id)
        if not a:
            continue
        if order.get(a.label, 0) < min_v:
            continue

        fb = latest_fb.get(tx.id)
        out.append({
            "transaction": {
                "id": tx.id,
                "amount": tx.amount,
                "date_iso": tx.date.isoformat(),
                "location": tx.location,
                "account": tx.account,
            },
            "assessment": {
                "risk_score": a.risk_score,
                "label": a.label,
                "recommended_action": a.recommended_action,
                "reasons": a.reasons.split(" | ") if a.reasons else [],
                "model_version": a.model_version,
                "created_at_iso": a.created_at.isoformat(),
            },
            "feedback": None if not fb else {
                "is_fraud": fb["is_fraud"],
                "note": fb["note"],
                "created_at_iso": fb["created_at"].isoformat(),
            }
        })

    return {"flagged": out}


@app.post("/feedback")
def set_feedback(body: FeedbackIn):
    store.set_feedback(body.transaction_id, body.is_fraud, body.note)
    return {"ok": True}


@app.post("/retrocheck")
def retrocheck(body: RetroIn):
    txs = store.list_transactions()
    txs.sort(key=lambda t: t.date)

    agent = FraudAgent()
    agent.fit(txs)

    since = datetime.min if body.all else (datetime.now() - timedelta(days=body.since_days))

    count = 0
    for i, tx in enumerate(txs):
        if tx.date < since:
            continue
        past = txs[:i]
        risk, label, action, reasons = agent.assess_one(tx, past)
        store.append_assessment(tx.id, risk, label, action, reasons, FraudAgent.MODEL_VERSION)
        count += 1

    return {"ok": True, "reassessed_count": count}

