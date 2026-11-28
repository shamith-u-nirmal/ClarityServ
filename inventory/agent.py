"""The AI agent: role briefings, purchase-order proposals behind a human approval gate, a check
that every number it says is grounded in the data, and a question box that reuses the
ambiguity resolver so it never guesses WHICH order or material a planner means.

Nothing here creates a PO or sends an email on its own:
  propose()  -> a PENDING proposal (no PO exists)
  approve()  -> the only way a po_created event is produced; also drafts (does not send) an email
  send_email() -> refuses unless the draft belongs to an approved proposal AND a person confirms
"""
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ambires import Resolver
from ambires.detectors import NLP, lexical, temporal_deixis
from ambires.schema import Ambiguity, Interpretation
from ambires.scorer import CueScorer

from .engine import MATERIALS, PROCESSING_DAYS

INV_LEX = json.loads((Path(__file__).parent.parent / "data" / "lexicon_inventory.json").read_text(encoding="utf-8"))
VAGUE = {k: {**v, "rx": re.compile(v["pattern"], re.I)} for k, v in INV_LEX["vague"].items()}
NUMBER = re.compile(r"(?<![\w-])(\d+(?:\.\d+)?)\s*(?:kg|m|l|litres?|liters?|units?|pcs)?\b", re.I)
DEMAND_WINDOW_DAYS = 14     # demand rate = order quantity created in the last 14 days / 14


class ApprovalRequired(Exception):
    """Raised when something tries to create a PO or send an email without human approval."""


@dataclass
class Proposal:
    id: str
    sku: str
    qty: int
    created: datetime
    eta_if_ordered: object
    facts: dict
    orders_helped: list
    text: str
    status: str = "PENDING"           # PENDING -> APPROVED / REJECTED
    decided_by: str = None
    decided_at: datetime = None
    email: dict = field(default_factory=dict)


class Agent:
    def __init__(self, engine):
        self.eng = engine
        self.proposals = {}
        self.outbox = []        # simulated: we never connect to a real mail server
        self.audit = []         # who did what, when
        self.id_offset = 0      # the app sets this to the number of approvals so far, so ids never repeat

    # ------------------------------------------------------------------ proposals
    def propose(self, now, only_sku=None):
        plan, short = self.eng.plan(now.date())
        made = []
        for sku, need in sorted(short.items()):
            if only_sku and sku != only_sku:
                continue
            if any(p.sku == sku and p.status == "PENDING" for p in self.proposals.values()):
                continue
            m = MATERIALS[sku]
            qty = math.ceil(need + m["safety"])
            eta = now.date() + timedelta(days=m["lead_days"])
            blocked = [oid for oid, pr in plan.items() if f"new PO for {sku}" in pr["depends_on"]]
            helped = [oid for oid in blocked if plan[oid]["crd"] >= eta + timedelta(days=PROCESSING_DAYS)]
            facts = {"on_hand": self.eng.on_hand[sku], "incoming": self.eng.incoming(sku),
                     "allocated": self.eng.allocated(sku), "net": self.eng.net_availability(sku),
                     "uncovered": round(need, 2), "safety": m["safety"], "qty": qty,
                     "lead_days": m["lead_days"], "orders_blocked": len(blocked), "orders_saved": len(helped),
                     "eta_day": eta.day}
            pid = f"P-{self.id_offset + len(self.proposals) + 1:03d}"
            text = (f"Order {qty} {m['unit']} of {m['name']} from {m['supplier']}. Open orders need "
                    f"{facts['allocated']:g} {m['unit']} but on hand ({facts['on_hand']:g}) plus incoming "
                    f"({facts['incoming']:g}) leaves {facts['uncovered']:g} {m['unit']} uncovered; adding safety "
                    f"stock {m['safety']} gives {qty}. Ordered today it arrives about {eta:%d %b} "
                    f"(lead time {m['lead_days']} days). It unblocks {len(blocked)} order(s); "
                    f"{len(helped)} of them could still meet their CRD"
                    + (f": {', '.join(helped)}." if helped else "."))
            p = Proposal(pid, sku, qty, now, eta, facts, helped, text)
            self.proposals[pid] = p
            self.audit.append((now, "agent", f"proposed {pid}"))
            made.append(p)
        return made

    def demand_rate(self, sku, now):
        """Average daily demand for a material over the last DEMAND_WINDOW_DAYS (master data if no orders)."""
        since = now - timedelta(days=DEMAND_WINDOW_DAYS)
        q = sum(qty for o in self.eng.orders.values() if o["status"] != "cancelled" and since <= o["created"] <= now
                for s, qty in o["lines"] if s == sku)
        return q / DEMAND_WINDOW_DAYS if q else MATERIALS[sku]["typical_qty"] / 7

    def restock_qty(self, sku, rule, now):
        """The two documented restock rules.
        qty:min  -> back to safety stock:            safety - net
        qty:lead -> also cover lead-time demand:     safety + demand_rate * lead_days - net"""
        m, net = MATERIALS[sku], self.eng.net_availability(sku)
        lead_demand = math.ceil(self.demand_rate(sku, now) * m["lead_days"]) if rule == "qty:lead" else 0
        return max(0, math.ceil(m["safety"] + lead_demand - net)), lead_demand

    def restock(self, now, sku, rule="qty:min", qty=None, prefix="C"):
        """A planner asked to restock one material. Returns (proposal or None, text, facts).
        Like propose(), this only creates a PENDING proposal; nothing is ordered until approve()."""
        m = MATERIALS[sku]
        want = math.ceil(qty) if qty is not None else self.restock_qty(sku, rule, now)[0]
        pend = [p for p in self.proposals.values() if p.sku == sku and p.status == "PENDING"]
        if pend and pend[-1].qty == want:      # the agent already proposed exactly this
            p = pend[-1]
            return p, f"Proposal {p.id} for {m['name']} is already waiting for your approval. {p.text}", p.facts
        replaced = ""
        for old in pend:                       # planner asked for a different quantity: theirs wins
            old.status = "SUPERSEDED"
            self.audit.append((now, "agent", f"{old.id} superseded by planner request"))
            replaced = f" (replaces {old.id})"
        f = {"on_hand": self.eng.on_hand[sku], "incoming": self.eng.incoming(sku), "allocated": self.eng.allocated(sku),
             "net": self.eng.net_availability(sku), "safety": m["safety"], "lead_days": m["lead_days"]}
        if qty is None:
            qty, lead_demand = self.restock_qty(sku, rule, now)
            f["lead_demand"] = lead_demand
        qty = math.ceil(qty)
        f["qty"] = qty
        state = (f"net availability is {f['net']:g} {m['unit']} ({f['on_hand']:g} on hand + {f['incoming']:g} incoming "
                 f"- {f['allocated']:g} allocated) and safety stock is {m['safety']}")
        if qty <= 0:
            return None, f"{m['name']}: {state}, so it is already at or above safety stock; no purchase order is needed.", f
        if "lead_demand" not in f:
            why = f"you asked for {qty} {m['unit']}"
        elif rule == "qty:lead":
            why = (f"adding the demand expected over the {m['lead_days']}-day lead time ({f['lead_demand']} {m['unit']}) "
                   f"gives {qty}")
        else:
            why = f"{qty} brings it back to safety stock"
        plan, _ = self.eng.plan(now.date())
        eta = now.date() + timedelta(days=m["lead_days"])
        blocked = [oid for oid, pr in plan.items() if f"new PO for {sku}" in pr["depends_on"]]
        helped = [oid for oid in blocked if plan[oid]["crd"] >= eta + timedelta(days=PROCESSING_DAYS)]
        f.update({"eta_day": eta.day, "orders_saved": len(helped)})
        pid = f"{prefix}-{self.id_offset + sum(p.id.startswith(prefix) for p in self.proposals.values()) + 1:03d}"
        text = (f"Order {qty} {m['unit']} of {m['name']} from {m['supplier']}: {state}; {why}. "
                f"Ordered today it arrives about {eta:%d %b} (lead time {m['lead_days']} days).")
        p = Proposal(pid, sku, qty, now, eta, f, helped, text)
        self.proposals[pid] = p
        self.audit.append((now, "agent", f"proposed {pid} ({rule}) on planner request"))
        return p, f"Proposal {pid}{replaced} is waiting for your approval. {text}", f

    def approve(self, pid, approver, now):
        """Human approval. Returns the po_created event to append to the stream."""
        if not approver:
            raise ApprovalRequired("a named person must approve")
        p = self.proposals[pid]
        if p.status != "PENDING":
            raise ValueError(f"{pid} is already {p.status}")
        p.status, p.decided_by, p.decided_at = "APPROVED", approver, now
        m = MATERIALS[p.sku]
        po_id = f"PO-A{pid[2:]}" if pid.startswith("P-") else f"PO-{pid[0]}{pid[2:]}"
        p.email = {"to": m["supplier"], "subject": f"Purchase order {po_id}: {p.qty} {m['unit']} {m['name']}",
                   "body": f"Dear {m['supplier']},\n\nPlease supply {p.qty} {m['unit']} of {m['name']} "
                           f"(our ref {po_id}), delivery by {p.eta_if_ordered:%d %b %Y}.\n\nApproved by {approver}.",
                   "approved_by": approver, "sent": False}
        self.audit.append((now, approver, f"approved {pid} -> {po_id}"))
        return {"event_id": f"APPROVAL-{pid}", "ts": now.isoformat(), "type": "po_created",
                "payload": {"po_id": po_id, "sku": p.sku, "qty": p.qty, "eta": str(p.eta_if_ordered)}}

    def reject(self, pid, approver, now, reason=""):
        p = self.proposals[pid]
        p.status, p.decided_by, p.decided_at = "REJECTED", approver, now
        self.audit.append((now, approver, f"rejected {pid} {reason}"))

    def send_email(self, pid, confirmed_by, now):
        p = self.proposals[pid]
        if p.status != "APPROVED" or not p.email or not confirmed_by:
            raise ApprovalRequired("emails go out only for approved POs and only when a person confirms")
        p.email["sent"] = True
        self.outbox.append({**p.email, "confirmed_by": confirmed_by, "at": now})
        self.audit.append((now, confirmed_by, f"sent email for {pid} (simulated outbox)"))

    # ------------------------------------------------------------------ briefings
    def briefing(self, role, now):
        """Returns a list of (text, facts). Every number in text must come from facts."""
        plan, _ = self.eng.plan(now.date())
        out = []
        risky = sorted((pr["slack"], oid) for oid, pr in plan.items() if pr["risk"] != "OK")
        if role == "planner":
            for slack, oid in risky[:6]:
                pr = plan[oid]
                cause = ", ".join(sorted(set(pr["depends_on"]))) or "stock on hand"
                out.append((f"{oid} ({pr['customer']}) is {pr['risk'].replace('_', ' ')}: projected ship "
                            f"{pr['projected_ship']:%d %b}, CRD {pr['crd']:%d %b}, slack {slack} days. Waiting on: {cause}.",
                            {"order": oid, "slack": slack, "ship_day": pr["projected_ship"].day, "crd_day": pr["crd"].day}))
            if not risky:
                out.append(("No open order is at risk of missing its CRD.", {}))
        elif role == "buyer":
            for p in self.proposals.values():
                if p.status == "PENDING":
                    out.append((f"{p.id} awaiting approval: {p.qty} {MATERIALS[p.sku]['unit']} of "
                                f"{MATERIALS[p.sku]['name']}, saves {len(p.orders_helped)} order(s).",
                                {"qty": p.qty, "saved": len(p.orders_helped)}))
            for sku, m in MATERIALS.items():
                net = self.eng.net_availability(sku)
                if net < m["safety"]:
                    out.append((f"{m['name']}: net availability {net:g} {m['unit']} vs safety stock {m['safety']}.",
                                {"net": net, "safety": m["safety"]}))
        elif role == "manager":
            open_n = sum(1 for o in self.eng.orders.values() if o["status"] == "open")
            late = sum(1 for _, oid in risky if plan[oid]["risk"] == "LATE")
            at = len(risky) - late
            out.append((f"{open_n} open orders: {late} projected late, {at} at risk, {open_n - len(risky)} on track.",
                        {"open": open_n, "late": late, "at_risk": at, "ok": open_n - len(risky)}))
            out.append((f"Data feed: {self.eng.events_applied} events applied, {self.eng.duplicates} duplicates "
                        f"ignored, {len(self.eng.quarantine)} malformed quarantined.",
                        {"applied": self.eng.events_applied, "dups": self.eng.duplicates,
                         "bad": len(self.eng.quarantine)}))
        return out

    # ------------------------------------------------------------------ grounding
    @staticmethod
    def grounded(text, facts):
        """True if every number written in the text appears among the fact values.
        Catches invented numbers, e.g. if an LLM is later used to reword the briefing."""
        allowed = {round(float(v), 6) for v in facts.values() if isinstance(v, (int, float))}
        words = re.sub(r"\b(?:O|PO|P|C|PO-A|PO-C|PO-X)-?\d+\b|\b\d+mm\b", " ", text)   # ids and product names
        nums = re.findall(r"-?\d+(?:\.\d+)?", words)
        bad = [n for n in nums if round(float(n), 6) not in allowed]
        return not bad, bad


# ---------------------------------------------------------------------- questions
INTENTS = [("propose_po", ("buy", "order more", "purchase", "reorder", "po for", "restock")),
           ("risk_list", ("at risk", "late", "problem", "risky", "miss")),
           ("availability", ("stock", "available", "availability", "how much", "do we have")),
           ("order_status", ("ship", "when", "status", "deliver", "ready"))]


def intent_of(text):
    low = text.lower()
    if VAGUE["restock"]["rx"].search(text):      # restock / top up / replenish ... from the inventory word list
        return "propose_po"
    for name, keys in INTENTS:
        if any(k in low for k in keys):
            return name
    return "order_status"


class Assistant:
    """Planner question box. Reuses ambires: same scorer, threshold, question and update logic;
    only the detectors are new (which order? which material? which Friday?)."""

    def __init__(self, engine, agent, tau=0.65, beta=2.0):
        self.eng, self.agent = engine, agent
        self.resolver = Resolver(CueScorer(beta), tau=tau, detector=self._detect)
        self.now = engine.last_ts or datetime(2026, 12, 1)

    # ---- helpers for the vague restock phrases (readings come from data/lexicon_inventory.json)
    def low_sets(self):
        """Each reading of "the low items" -> the materials it would select, using the live numbers."""
        _, short = self.eng.plan(self.now.date())
        rule = {"low:net": lambda s, m: self.eng.net_availability(s) < m["safety"],
                "low:shelf": lambda s, m: self.eng.on_hand[s] < m["safety"],
                "low:orders": lambda s, m: short.get(s, 0) > 1e-9}
        return [(r, sorted(s for s, m in MATERIALS.items() if rule[r["id"]](s, m))) for r in VAGUE["low"]["readings"]]

    def distinct_low(self):
        """Readings that select a different, non-empty set of materials (duplicates dropped)."""
        seen, out = set(), []
        for r, skus in self.low_sets():
            if skus and tuple(skus) not in seen:
                seen.add(tuple(skus))
                out.append((r, skus))
        return out

    @staticmethod
    def mentioned(text):
        """Materials the text names for sure, and all materials an ambiguous word could mean."""
        sure, maybe = set(), set()
        for w in re.findall(r"[A-Za-z]+", text.lower()):
            skus = [s for s, m in MATERIALS.items() if w in m["aliases"]]
            (sure if len(skus) == 1 else maybe).update(skus)
        return sure, maybe | sure

    @staticmethod
    def explicit_qty(text):
        m = NUMBER.search(re.sub(r"\b\d+mm\b", " ", text))
        return float(m.group(1)) if m else None

    @staticmethod
    def _amb(kind, m_or_span, readings):
        start, end, trig = m_or_span
        interps = [Interpretation(r["id"], r["label"], r["cues"], r["prior"], label=lab) for r, lab in readings]
        return Ambiguity(kind, trig, start, end, interps)

    def _open(self):
        return {oid: o for oid, o in self.eng.orders.items() if o["status"] == "open"}

    def _detect(self, text):
        out, opened = [], self._open()
        for cust in sorted({o["customer"] for o in opened.values()}):
            for m in re.finditer(rf"\b{re.escape(cust)}\b", text, re.I):
                oids = sorted(oid for oid, o in opened.items() if o["customer"] == cust)
                if len(oids) > 1:
                    interps = []
                    for oid in oids:
                        o = opened[oid]
                        words = {w.lower() for s, _ in o["lines"] for w in re.findall(r"[a-zA-Z]+", MATERIALS[s]["name"])}
                        mats = ", ".join(MATERIALS[s]["name"] for s, _ in o["lines"])
                        interps.append(Interpretation(f"order:{oid}", f"{oid} ({mats}, due {o['crd']:%d %b})",
                                                      sorted(words | {oid.split('-')[1]}), 1 / len(oids),
                                                      label=f"{oid}: {mats}, due {o['crd']:%d %b}"))
                    out.append(Ambiguity("referential", m.group(0), m.start(), m.end(), interps))
        alias_map = {}
        for sku, mat in MATERIALS.items():
            for a in mat["aliases"]:
                alias_map.setdefault(a, []).append(sku)
        for m in re.finditer(r"[A-Za-z]+", text):
            skus = alias_map.get(m.group(0).lower(), [])
            if len(skus) > 1:
                interps = [Interpretation(f"sku:{s}", MATERIALS[s]["name"],
                                          [a for a in MATERIALS[s]["aliases"] if a != m.group(0).lower()]
                                          + [w.lower() for w in re.findall(r"[a-zA-Z]+", MATERIALS[s]["name"])
                                             if w.lower() != m.group(0).lower()],
                                          1 / len(skus), label=MATERIALS[s]["name"]) for s in skus]
                out.append(Ambiguity("lexical", m.group(0), m.start(), m.end(), interps))
        doc = NLP(text)
        out += temporal_deixis(doc)
        restock = intent_of(text) == "propose_po"
        # inventory word list: does "order" mean a customer order or a purchase order?
        named = re.search(r"\b(?:O|PO|PO-A|PO-C)-?\d+\b", text, re.I) or any(
            re.search(rf"\b{re.escape(o['customer'])}\b", text, re.I) for o in opened.values())
        if not restock and not named:
            out += lexical(doc, INV_LEX["words"])
        # vague phrase 1: WHICH items are "the low items"? Ask only if the readings pick different materials.
        sure, maybe = self.mentioned(text)
        low = VAGUE["low"]["rx"].search(text)
        verb = VAGUE["restock"]["rx"].search(text)
        if (low or (restock and not maybe)) and len(self.distinct_low()) > 1:
            m = low or verb
            readings = [(r, f"{r['label'].split(' (')[0]}: " + ", ".join(MATERIALS[s]["name"] for s in skus))
                        for r, skus in self.distinct_low()]
            out.append(self._amb("scope", (m.start(), m.end(), m.group(0)), readings))
        # vague phrase 2: HOW MUCH is "restock"? Ask only if the two rules give different quantities.
        if restock and verb and self.explicit_qty(text) is None:
            cands = maybe or {s for _, skus in self.low_sets() for s in skus}
            if any(self.agent.restock_qty(s, "qty:min", self.now)[0] != self.agent.restock_qty(s, "qty:lead", self.now)[0]
                   for s in cands):
                readings = [(r, r["label"]) for r in VAGUE["restock"]["readings"]]
                out.append(self._amb("quantity", (verb.start(), verb.end(), verb.group(0)), readings))
        return out

    def ask(self, text, context="", now=None):
        self.now = now or self.now
        return self.resolver.analyze(text, context)

    def reply(self, analysis, answer):
        return self.resolver.update(analysis, answer)

    def respond(self, analysis, now):
        """Answer once nothing is ambiguous any more. Returns (text, facts)."""
        text, chosen = analysis.text, list(analysis.chosen.values())
        orders = [c.split(":", 1)[1] for c in chosen if c.startswith("order:")]
        skus = [c.split(":", 1)[1] for c in chosen if c.startswith("sku:")]
        orders += [o for o in re.findall(r"\bO-\d+\b", text, re.I) if o.upper() in self.eng.orders]
        opened = self._open()
        for cust in {o["customer"] for o in opened.values()}:               # unambiguous customers
            ids = [oid for oid, o in opened.items() if o["customer"] == cust]
            if len(ids) == 1 and re.search(rf"\b{cust}\b", text, re.I):
                orders.append(ids[0])
        for sku, mat in MATERIALS.items():                                 # unambiguous material words
            if any(re.search(rf"\b{a}\b", text, re.I) for a in mat["aliases"]
                   if sum(a in m["aliases"] for m in MATERIALS.values()) == 1):
                skus.append(sku)
        orders, skus = list(dict.fromkeys(o.upper() for o in orders)), list(dict.fromkeys(skus))
        intent = intent_of(text)
        plan, _ = self.eng.plan(now.date())
        lines, facts = [], {}
        self.now = now
        if intent == "propose_po":
            scope = next((c for c in chosen if c.startswith("low:")), None)
            rule = next((c for c in chosen if c.startswith("qty:")), "qty:min")
            qty = self.explicit_qty(text)
            if not skus:
                if scope:
                    skus = dict((r["id"], v) for r, v in self.low_sets())[scope]
                else:                           # all readings agreed (or only one picks anything)
                    d = self.distinct_low()
                    skus = d[0][1] if d else []
                if not skus:
                    label = next((r["label"] for r in VAGUE["low"]["readings"] if r["id"] == scope), None)
                    lines.append(f"Nothing matches \"{label.split(' (')[0]}\" any more, so no purchase order is needed."
                                 if label else "Nothing is low right now: every material is at or above its safety stock.")
            self.last_proposals = []
            for s in skus:
                p, t, f = self.agent.restock(now, s, rule, qty)
                lines.append(t)
                facts.update({f"{s}_{k}": v for k, v in f.items()})
                if p:
                    self.last_proposals.append(p)
        elif "order.purchase" in chosen:
            pos = [(pid, po) for pid, po in sorted(self.eng.pos.items(), key=lambda x: x[1]["eta"])
                   if po["qty"] - po["received"] > 0 and (not skus or po["sku"] in skus)]
            for pid, po in pos[:8]:
                m, rem = MATERIALS[po["sku"]], po["qty"] - po["received"]
                lines.append(f"{pid}: {rem:g} {m['unit']} of {m['name']} from {m['supplier']}, due {po['eta']:%d %b}.")
                facts.update({f"{pid}_rem": rem, f"{pid}_eta": po["eta"].day})
            if not pos:
                lines.append("No purchase order is waiting to arrive.")
        elif intent == "availability" and skus:
            for s in skus:
                m = MATERIALS[s]
                f = {"on_hand": self.eng.on_hand[s], "incoming": self.eng.incoming(s),
                     "allocated": self.eng.allocated(s), "net": self.eng.net_availability(s)}
                facts.update(f)
                lines.append(f"{m['name']}: on hand {f['on_hand']:g} + incoming {f['incoming']:g} - allocated "
                             f"{f['allocated']:g} = net {f['net']:g} {m['unit']}.")
        elif intent == "risk_list" or not orders:
            limit = None
            for c in chosen:
                if c.startswith("next:"):
                    wd = re.search(r"next (\w+)", text, re.I).group(1).lower()
                    target = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"].index(wd)
                    days = (target - now.weekday()) % 7 or 7
                    limit = now.date() + timedelta(days=days + (7 if c == "next:following" else 0))
            risky = [(oid, pr) for oid, pr in plan.items() if pr["risk"] != "OK" and (not limit or pr["crd"] <= limit)]
            lines.append(f"{len(risky)} order(s) at risk" + (f" with CRD by {limit:%d %b}" if limit else "") + ": "
                         + ("; ".join(f"{oid} ({pr['risk'].replace('_', ' ')}, slack {pr['slack']} days)" for oid, pr in risky[:8]) or "none") + ".")
            facts.update({"n": len(risky), **{f"s{i}": pr["slack"] for i, (_, pr) in enumerate(risky[:8])}})
            if limit:
                facts["limit_day"] = limit.day
        if intent in ("order_status",) or (orders and not lines):
            for oid in orders:
                pr = plan.get(oid)
                if pr:
                    lines.append(f"{oid} ({pr['customer']}): projected ship {pr['projected_ship']:%d %b} vs CRD "
                                 f"{pr['crd']:%d %b}, slack {pr['slack']} days ({pr['risk'].replace('_', ' ')}).")
                    facts.update({f"{oid}_slack": pr["slack"], f"{oid}_ship": pr["projected_ship"].day,
                                  f"{oid}_crd": pr["crd"].day})
        return " ".join(lines) or "I could not find an order or material in that question.", facts
