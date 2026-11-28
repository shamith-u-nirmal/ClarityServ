"""Inventory engine: turns a stream of events into stock, allocation, order risk and alerts.

Design rules (these are the "documented rules" the brief asks for):

* State is derived ONLY from events, so replaying the same file always gives the same state
  (re-runnable). Events are applied in arrival order.
* Duplicate events (same event_id) are skipped; malformed events go to a quarantine list with a
  reason and never change state.
* Net availability per material  =  on_hand + incoming (open PO quantity) - allocated (open order demand).
* ALLOCATION RULE: open orders are served Earliest-CRD-first (ties: earlier created, then order id).
  Each order line takes stock from on-hand first, then from open purchase orders in ETA order.
  Anything still uncovered needs a new PO, assumed to arrive after the supplier lead time.
* Projected ship date = latest material-ready date over the order's lines + PROCESSING_DAYS.
  Risk: LATE if projected ship > CRD; AT_RISK if slack <= RISK_BUFFER_DAYS; else OK.
"""
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

MATERIALS = json.loads((Path(__file__).parent.parent / "data" / "inventory" / "materials.json")
                       .read_text(encoding="utf-8"))
PROCESSING_DAYS = 1
RISK_BUFFER_DAYS = 2
FEED_GAP_HOURS = 3          # no events for longer than this -> feed-failure alert
MALFORMED_WINDOW, MALFORMED_LIMIT = 20, 5   # >= 5 malformed in the last 20 raw events -> alert
SPIKE_FACTOR = 3.0          # order line > 3x the median of earlier lines for that material
DISCREPANCY_TOL = 0.05      # physical count differs from book by more than 5%

TYPES = {"stock_count", "receipt", "po_created", "po_eta_update", "order_created",
         "order_shipped", "order_cancelled", "heartbeat"}


def _date(s):
    return date.fromisoformat(str(s)[:10])


def validate(raw, known_pos, known_orders):
    """Return (event, None) if usable, else (None, reason)."""
    if not isinstance(raw, dict):
        return None, "not a JSON object"
    for k in ("event_id", "ts", "type"):
        if k not in raw:
            return None, f"missing {k}"
    if raw["type"] not in TYPES:
        return None, f"unknown type {raw['type']!r}"
    try:
        ts = datetime.fromisoformat(str(raw["ts"]))
    except ValueError:
        return None, "bad timestamp"
    p = raw.get("payload", {})
    if not isinstance(p, dict):
        return None, "payload is not an object"

    def qty_ok(q, allow_zero=False):
        return isinstance(q, (int, float)) and not isinstance(q, bool) and (q >= 0 if allow_zero else q > 0)

    t = raw["type"]
    try:
        if t in ("stock_count", "receipt", "po_created"):
            if p.get("sku") not in MATERIALS:
                return None, f"unknown sku {p.get('sku')!r}"
            if not qty_ok(p.get("qty"), allow_zero=(t == "stock_count")):
                return None, f"bad qty {p.get('qty')!r}"
        if t == "po_created":
            if not p.get("po_id"):
                return None, "missing po_id"
            _date(p["eta"])
        if t == "po_eta_update":
            if p.get("po_id") not in known_pos:
                return None, f"unknown PO {p.get('po_id')!r}"
            _date(p["eta"])
        if t == "order_created":
            if not p.get("order_id") or not p.get("customer"):
                return None, "missing order_id/customer"
            _date(p["crd"])
            lines = p.get("lines")
            if not lines or any(l.get("sku") not in MATERIALS or not qty_ok(l.get("qty")) for l in lines):
                return None, "bad order lines"
        if t in ("order_shipped", "order_cancelled") and p.get("order_id") not in known_orders:
            return None, f"unknown order {p.get('order_id')!r}"
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        return None, f"bad field ({e.__class__.__name__})"
    return {"event_id": str(raw["event_id"]), "ts": ts, "type": t, "payload": p}, None


@dataclass
class Alert:
    ts: datetime
    kind: str            # STOCKOUT_RISK, LOW_STOCK, ORDER_RISK, SUPPLIER_DELAY, DEMAND_SPIKE,
    key: tuple           # DISCREPANCY, FEED_GAP, FEED_MALFORMED
    message: str
    evidence: list = field(default_factory=list)   # event ids the alert is based on
    audience: tuple = ("planner",)


class Engine:
    def __init__(self):
        self.on_hand = defaultdict(float)
        self.pos = {}            # po_id -> {sku, qty, received, eta, created}
        self.orders = {}         # order_id -> {customer, lines, crd, created, status, shipped}
        self.seen = set()
        self.duplicates = 0
        self.quarantine = []     # (raw, reason)
        self.recent_raw = []     # True if malformed, for the rolling window
        self.alerts = []
        self.active = set()      # keys of alerts currently "on" (avoid repeating)
        self.last_ts = None
        self.line_history = defaultdict(list)
        self.first_flag = {}     # order_id -> first time flagged AT_RISK/LATE
        self.events_applied = 0
        self.stock_known = set()   # materials with an opening count/receipt (no discrepancy alert before)

    # ------------------------------------------------------------------ ingest
    def ingest(self, raw):
        ev, reason = validate(raw, self.pos, self.orders)
        self.recent_raw = (self.recent_raw + [ev is None])[-MALFORMED_WINDOW:]
        if ev is None:
            self.quarantine.append((raw, reason))
            if sum(self.recent_raw) >= MALFORMED_LIMIT:
                self._raise(self.last_ts or datetime.min, "FEED_MALFORMED", ("FEED_MALFORMED",),
                            f"{sum(self.recent_raw)} of the last {len(self.recent_raw)} events were malformed "
                            f"(latest reason: {reason})", audience=("planner", "manager"))
            elif ("FEED_MALFORMED",) in self.active and sum(self.recent_raw) <= 1:
                self.active.discard(("FEED_MALFORMED",))
            return False
        if ev["event_id"] in self.seen:
            self.duplicates += 1
            return False
        self.seen.add(ev["event_id"])
        if self.last_ts and ev["ts"] - self.last_ts > timedelta(hours=FEED_GAP_HOURS):
            self.active.discard(("FEED_GAP",))      # feed is back
        self.last_ts = max(self.last_ts, ev["ts"]) if self.last_ts else ev["ts"]
        self._apply(ev)
        self.events_applied += 1
        if ev["type"] != "heartbeat":
            self.refresh(ev["ts"])
        return True

    def check_feed(self, now):
        """Call on a clock tick: raises FEED_GAP if nothing arrived for FEED_GAP_HOURS."""
        if self.last_ts and now - self.last_ts > timedelta(hours=FEED_GAP_HOURS):
            self._raise(now, "FEED_GAP", ("FEED_GAP",),
                        f"No events received for {(now - self.last_ts).total_seconds() / 3600:.0f} h "
                        f"(last at {self.last_ts:%d %b %H:%M}); numbers may be stale",
                        audience=("planner", "buyer", "manager"))

    def _apply(self, ev):
        p, t, ts, eid = ev["payload"], ev["type"], ev["ts"], ev["event_id"]
        if t == "stock_count":
            book = self.on_hand[p["sku"]]
            if p["sku"] in self.stock_known and abs(p["qty"] - book) > max(1.0, DISCREPANCY_TOL * book):
                m = MATERIALS[p["sku"]]
                self._raise(ts, "DISCREPANCY", ("DISCREPANCY", p["sku"], eid),
                            f"Physical count of {m['name']} is {p['qty']:g} {m['unit']} but the book said "
                            f"{book:g} {m['unit']} (difference {p['qty'] - book:+g})", [eid],
                            audience=("planner", "manager"))
            self.on_hand[p["sku"]] = float(p["qty"])
            self.stock_known.add(p["sku"])
        elif t == "receipt":
            self.on_hand[p["sku"]] += p["qty"]
            self.stock_known.add(p["sku"])
            po = self.pos.get(p.get("po_id"))
            if po:
                po["received"] += p["qty"]
        elif t == "po_created":
            self.pos[p["po_id"]] = {"sku": p["sku"], "qty": float(p["qty"]), "received": 0.0,
                                    "eta": _date(p["eta"]), "created": ts, "event": eid}
        elif t == "po_eta_update":
            po = self.pos[p["po_id"]]
            new = _date(p["eta"])
            if new > po["eta"]:
                m = MATERIALS[po["sku"]]
                self._raise(ts, "SUPPLIER_DELAY", ("SUPPLIER_DELAY", p["po_id"], new),
                            f"{m['supplier']} moved PO {p['po_id']} ({po['qty'] - po['received']:g} {m['unit']} "
                            f"{m['name']}) from {po['eta']:%d %b} to {new:%d %b} (+{(new - po['eta']).days} days)",
                            [eid, po["event"]], audience=("planner", "buyer"))
            po["eta"] = new
        elif t == "order_created":
            for line in p["lines"]:
                hist = self.line_history[line["sku"]]
                m = MATERIALS[line["sku"]]
                usual = statistics.median(hist) if len(hist) >= 3 else m["typical_qty"]   # master data until 3 orders seen
                if line["qty"] > SPIKE_FACTOR * usual:
                    self._raise(ts, "DEMAND_SPIKE", ("DEMAND_SPIKE", p["order_id"], line["sku"]),
                                f"Order {p['order_id']} ({p['customer']}) needs {line['qty']:g} {m['unit']} of "
                                f"{m['name']}, {line['qty'] / usual:.1f}x the usual order size",
                                [eid], audience=("planner", "buyer"))
                hist.append(line["qty"])
            self.orders[p["order_id"]] = {"customer": p["customer"], "crd": _date(p["crd"]),
                                          "lines": [(l["sku"], float(l["qty"])) for l in p["lines"]],
                                          "created": ts, "status": "open", "shipped": None, "event": eid}
        elif t == "order_shipped":
            o = self.orders[p["order_id"]]
            if o["status"] == "open":
                for sku, q in o["lines"]:
                    self.on_hand[sku] -= q
                o["status"], o["shipped"] = "shipped", ts.date()
        elif t == "order_cancelled":
            self.orders[p["order_id"]]["status"] = "cancelled"

    # ------------------------------------------------------------------ numbers
    def incoming(self, sku):
        return sum(max(0.0, po["qty"] - po["received"]) for po in self.pos.values() if po["sku"] == sku)

    def allocated(self, sku):
        return sum(q for o in self.orders.values() if o["status"] == "open" for s, q in o["lines"] if s == sku)

    def net_availability(self, sku):
        return self.on_hand[sku] + self.incoming(sku) - self.allocated(sku)

    def plan(self, today):
        """Apply the allocation rule. Returns {order_id: {...projection...}} and shortfall per sku."""
        avail = {s: self.on_hand[s] for s in MATERIALS}
        queues = {s: sorted([[po["eta"], po["qty"] - po["received"], pid] for pid, po in self.pos.items()
                             if po["sku"] == s and po["qty"] - po["received"] > 0]) for s in MATERIALS}
        out, shortfall = {}, defaultdict(float)
        open_orders = sorted(((oid, o) for oid, o in self.orders.items() if o["status"] == "open"),
                             key=lambda x: (x[1]["crd"], x[1]["created"], x[0]))
        for oid, o in open_orders:
            ready_dates, sources, covered_now = [], [], True
            for sku, qty in o["lines"]:
                take = min(max(avail[sku], 0.0), qty)
                avail[sku] -= take
                need, ready = qty - take, today
                if need > 0:
                    covered_now = False
                while need > 1e-9 and queues[sku]:
                    eta, rem, pid = queues[sku][0]
                    t = min(rem, need)
                    queues[sku][0][1] -= t
                    need -= t
                    ready = max(ready, eta)
                    sources.append(pid)
                    if queues[sku][0][1] <= 1e-9:
                        queues[sku].pop(0)
                if need > 1e-9:
                    shortfall[sku] += need
                    ready = max(ready, today + timedelta(days=MATERIALS[sku]["lead_days"]))
                    sources.append(f"new PO for {sku}")
                ready_dates.append(ready)
            ship = max(ready_dates) + timedelta(days=PROCESSING_DAYS)
            slack = (o["crd"] - ship).days
            risk = "LATE" if slack < 0 else "AT_RISK" if slack <= RISK_BUFFER_DAYS else "OK"
            out[oid] = {"customer": o["customer"], "crd": o["crd"], "projected_ship": ship, "slack": slack,
                        "risk": risk, "covered_now": covered_now, "depends_on": sources}
        return out, dict(shortfall)

    def refresh(self, ts):
        """Recompute projections and raise/clear stock and order-risk alerts."""
        projections, _ = self.plan(ts.date())
        for sku, m in MATERIALS.items():
            net = self.net_availability(sku)
            if net < 0:
                self._raise(ts, "STOCKOUT_RISK", ("STOCKOUT_RISK", sku),
                            f"{m['name']}: net availability {net:g} {m['unit']} (on hand {self.on_hand[sku]:g} + "
                            f"incoming {self.incoming(sku):g} - allocated {self.allocated(sku):g})",
                            audience=("planner", "buyer"))
                self.active.discard(("LOW_STOCK", sku))
            else:
                self.active.discard(("STOCKOUT_RISK", sku))
                if net < m["safety"]:
                    self._raise(ts, "LOW_STOCK", ("LOW_STOCK", sku),
                                f"{m['name']}: net availability {net:g} {m['unit']} is below safety stock "
                                f"{m['safety']} {m['unit']}", audience=("buyer",))
                else:
                    self.active.discard(("LOW_STOCK", sku))
        for oid, pr in projections.items():
            key = ("ORDER_RISK", oid)
            if pr["risk"] in ("LATE", "AT_RISK"):
                self.first_flag.setdefault(oid, ts)
                level = (key, pr["risk"])
                if level not in self.active:
                    self.active.discard((key, "AT_RISK"))
                    self.active.discard((key, "LATE"))
                    self.active.add(level)
                    self.alerts.append(Alert(ts, "ORDER_RISK", key,
                        f"Order {oid} ({pr['customer']}) is {pr['risk'].replace('_', ' ')}: projected ship "
                        f"{pr['projected_ship']:%d %b} vs CRD {pr['crd']:%d %b} (slack {pr['slack']} days)",
                        [self.orders[oid]["event"]], ("planner", "manager")))
            else:
                self.active.discard((key, "LATE"))
                self.active.discard((key, "AT_RISK"))

    def _raise(self, ts, kind, key, message, evidence=None, audience=("planner",)):
        if key in self.active:
            return
        self.active.add(key)
        self.alerts.append(Alert(ts, kind, key, message, evidence or [], tuple(audience)))

    # ------------------------------------------------------------------ helpers
    def snapshot_hash(self):
        """A fingerprint of the business state, used to prove replays are identical."""
        stock = tuple((s, round(self.on_hand[s], 6)) for s in sorted(MATERIALS))
        pos = tuple(sorted((k, v["sku"], v["qty"], v["received"], str(v["eta"])) for k, v in self.pos.items()))
        orders = tuple(sorted((k, v["status"], str(v["crd"])) for k, v in self.orders.items()))
        return hash((stock, pos, orders))


def load_events(path):
    """Read a JSONL file. Lines that are not valid JSON are kept as raw strings (they get quarantined)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append(line)
    return out


def run(events, ticks=True):
    """Replay a list of raw events. With ticks, check the feed every hour of event time."""
    eng = Engine()
    for raw in events:
        if ticks and eng.last_ts and isinstance(raw, dict):
            try:
                ts = datetime.fromisoformat(str(raw.get("ts")))
                t = eng.last_ts + timedelta(hours=1)
                while t < ts:
                    eng.check_feed(t)
                    t += timedelta(hours=1)
            except ValueError:
                pass
        eng.ingest(raw)
    return eng
