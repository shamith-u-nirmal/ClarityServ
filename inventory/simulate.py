"""Seeded factory simulator with KNOWN injected problems (the ground truth for evaluation).

It produces a 30-day event stream: opening stock counts, customer orders, a normal planner's
purchase orders and their receipts, hourly connector heartbeats, and order shipments. A warehouse
ships an order once all its material is on hand and its ship window (CRD - 2 days) is open, so
each order's ACTUAL ship date is known; that is how we know which orders really missed their CRD.

Injected problems (each with its timestamp): a supplier delay, a demand spike, a stock
discrepancy, a 6-hour feed outage, and a burst of malformed events. On top of that, about 4% of
events are re-sent as duplicates and about 2% are malformed.
"""
import random
from datetime import datetime, timedelta

from .engine import MATERIALS, Engine

START = datetime(2026, 12, 1)
CUSTOMERS = ["Acme", "Zenith", "Orion", "Nova"]
SKUS = list(MATERIALS)


def _business(rng, horizon, problems, extra_pos):
    ev, truth, n = [], [], 0
    for s, m in MATERIALS.items():
        ev.append([START, "stock_count", {"sku": s, "qty": m["typical_qty"] * 4}])
    for d in range(horizon - 6):
        for _ in range(rng.choice([1, 2, 2, 3])):
            n += 1
            ts = START + timedelta(days=d, hours=rng.randint(8, 15), minutes=rng.randint(0, 59))
            lines = [{"sku": s, "qty": round(MATERIALS[s]["typical_qty"] * rng.uniform(0.5, 1.5))}
                     for s in rng.sample(SKUS, rng.choice([1, 1, 2]))]
            ev.append([ts, "order_created", {"order_id": f"O-{100 + n}", "customer": rng.choice(CUSTOMERS),
                                             "lines": lines, "crd": str((ts + timedelta(days=rng.randint(8, 16))).date())}])
    pos, p = [], 0
    for i, (s, m) in enumerate(MATERIALS.items()):          # the "normal planner": a PO every 4 days
        for d in range(i % 4, horizon, 4):
            p += 1
            ts = START + timedelta(days=d, hours=9)
            qty = round(m["typical_qty"] * 1.5 * rng.uniform(0.8, 1.2))
            pos.append([f"PO-{p:03d}", s, qty, ts, (ts + timedelta(days=m["lead_days"])).date()])
    for k, (ts, s, qty) in enumerate(extra_pos):               # what-if: approved agent proposals
        pos.append([f"PO-X{k:02d}", s, qty, ts, (ts + timedelta(days=MATERIALS[s]["lead_days"])).date()])
    delayed = None
    if problems:
        cands = [x for x in pos if 8 <= (x[4] - START.date()).days <= 16 and not x[0].startswith("PO-X")]
        delayed = rng.choice(cands)
    for pid, s, qty, ts, eta in pos:
        ev.append([ts, "po_created", {"po_id": pid, "sku": s, "qty": qty, "eta": str(eta)}])
        arrive = eta
        if delayed and pid == delayed[0]:
            upd = datetime.combine(eta, datetime.min.time()) - timedelta(days=3) + timedelta(hours=11)
            arrive = eta + timedelta(days=6)
            ev.append([upd, "po_eta_update", {"po_id": pid, "eta": str(arrive)}])
            truth.append({"problem": "supplier delay", "alert": "SUPPLIER_DELAY", "ts": upd, "match": pid})
        rts = datetime.combine(arrive, datetime.min.time()) + timedelta(hours=10)
        ev.append([rts, "receipt", {"sku": s, "qty": qty, "po_id": pid}])
    if problems:
        s = rng.choice(SKUS)
        ts = START + timedelta(days=12, hours=10)
        ev.append([ts, "order_created", {"order_id": "O-SPIKE", "customer": rng.choice(CUSTOMERS),
                   "lines": [{"sku": s, "qty": MATERIALS[s]["typical_qty"] * 5}],
                   "crd": str((ts + timedelta(days=11)).date())}])
        truth.append({"problem": "demand spike", "alert": "DEMAND_SPIKE", "ts": ts, "match": "O-SPIKE"})
        ev.append([START + timedelta(days=15, hours=9), "count_loss", {"sku": rng.choice(SKUS), "keep": 0.4}])
        truth.append({"problem": "stock discrepancy", "alert": "DISCREPANCY",
                      "ts": START + timedelta(days=15, hours=9), "match": None})
    return ev, truth


def simulate(seed=0, horizon=30, problems=True, extra_pos=(), noise=True):
    rng = random.Random(seed)
    business, truth = _business(rng, horizon, problems, extra_pos)
    outage = (START + timedelta(days=20, hours=8), START + timedelta(days=20, hours=14)) if problems else None
    if outage:
        for e in business:                         # events during the outage are recorded late
            if outage[0] <= e[0] < outage[1]:
                e[0] = outage[1]
        truth.append({"problem": "feed outage", "alert": "FEED_GAP", "ts": outage[0], "match": None})
    business.sort(key=lambda e: (e[0], e[1] != "stock_count"))

    # ---- play the factory day by day to get shipments (the ground truth of lateness)
    eng, clean, i, k = Engine(), [], 0, 0

    def emit(ts, typ, payload):
        nonlocal k
        k += 1
        raw = {"event_id": f"E{k:05d}", "ts": ts.isoformat(), "type": typ, "payload": payload}
        clean.append(raw)
        eng.ingest(raw)

    hours = [START + timedelta(hours=h) for h in range(horizon * 24)]
    for h in hours:
        while i < len(business) and business[i][0] <= h:
            ts, typ, p = business[i]
            if typ == "count_loss":                  # physical stock lost; the count reveals it
                emit(ts, "stock_count", {"sku": p["sku"], "qty": round(eng.on_hand[p["sku"]] * p["keep"])})
                next(t for t in truth if t["problem"] == "stock discrepancy")["match"] = p["sku"]
            else:
                emit(ts, typ, p)
            i += 1
        if not (outage and outage[0] <= h < outage[1]):
            emit(h, "heartbeat", {"source": "erp-connector"})
        if h.hour == 16:                             # daily shipping run
            plan, _ = eng.plan(h.date())
            for oid in sorted(plan, key=lambda o: (plan[o]["crd"], o)):
                if plan[oid]["covered_now"] and h.date() >= plan[oid]["crd"] - timedelta(days=2):
                    emit(h, "order_shipped", {"order_id": oid})
    end = START + timedelta(days=horizon)
    orders = {oid: {"crd": o["crd"], "shipped": o["shipped"],
                    "late": o["shipped"] is None or o["shipped"] > o["crd"]}
              for oid, o in eng.orders.items() if o["crd"] < end.date()}

    # ---- transport noise: duplicates and malformed events (they must not change any number)
    events, injected_bad = [], 0
    burst_at = START + timedelta(days=24, hours=10) if problems else None
    pending_dups = []
    for raw in clean:
        if burst_at and raw["ts"] >= burst_at.isoformat():
            for j in range(8):
                events.append({"event_id": f"BAD{j}", "ts": "not-a-time", "type": "receipt"})
            injected_bad += 8
            truth.append({"problem": "malformed burst", "alert": "FEED_MALFORMED", "ts": burst_at, "match": None})
            burst_at = None
        events.append(raw)
        if noise and rng.random() < 0.04:
            pending_dups.append((len(events) + rng.randint(1, 30), dict(raw)))
        if noise and rng.random() < 0.02:
            events.append(rng.choice([
                {"event_id": f"M{len(events)}", "ts": raw["ts"], "type": "receipt", "payload": {"sku": "STEEL-SHEET", "qty": "abc"}},
                {"event_id": f"M{len(events)}", "ts": raw["ts"], "type": "teleport", "payload": {}},
                {"event_id": f"M{len(events)}", "type": "receipt", "payload": {"sku": "CU-WIRE", "qty": 5}},
                '{"event_id": "broken json',
            ]))
            injected_bad += 1
        while pending_dups and pending_dups[0][0] <= len(events):
            events.append(pending_dups.pop(0)[1])
    events += [d for _, d in pending_dups]
    return {"events": events, "clean": clean, "truth": truth, "orders": orders,
            "injected_malformed": injected_bad, "end": end}
