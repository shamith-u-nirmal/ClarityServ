"""Evaluate the inventory platform on simulated streams with KNOWN injected problems.

python -m eval.inventory_eval --seeds 20

Answers the brief's three evaluation questions:
  1. Detects problems early and correctly?  -> detection rate + lag for 5 injected problem types,
     false alerts, and order-risk precision/recall/lead time vs a reactive planner.
  2. Numbers and agent outputs trustworthy? -> replay determinism, duplicate/malformed robustness,
     an independent recomputation of stock, and a grounding check on every agent sentence.
  3. Improves planner outcomes?             -> what-if: late orders with no action, with a reactive
     planner, and with the agent's PO proposals approved (2 h human approval delay).
Everything is simulated; say so when you present it.
"""
import argparse
import random
import statistics
from collections import defaultdict
from datetime import datetime, timedelta

from inventory.agent import Agent
from inventory.engine import MATERIALS, Engine, run
from inventory.simulate import simulate

PROBLEM_KINDS = {"SUPPLIER_DELAY", "DEMAND_SPIKE", "DISCREPANCY", "FEED_GAP", "FEED_MALFORMED"}


class NaiveEngine(Engine):
    """Same engine but WITHOUT duplicate protection: shows what goes wrong without it."""
    def ingest(self, raw):
        if isinstance(raw, dict):
            self.seen.discard(str(raw.get("event_id")))
        return super().ingest(raw)


def independent_on_hand(clean_events):
    """A second, separate calculation of stock (no allocation logic), to cross-check the engine."""
    stock, orders = defaultdict(float), {}
    for e in clean_events:
        p = e["payload"]
        if e["type"] == "stock_count":
            stock[p["sku"]] = p["qty"]
        elif e["type"] == "receipt":
            stock[p["sku"]] += p["qty"]
        elif e["type"] == "order_created":
            orders[p["order_id"]] = p["lines"]
        elif e["type"] == "order_shipped":
            for l in orders[p["order_id"]]:
                stock[l["sku"]] -= l["qty"]
    return stock


def proposal_timeline(events):
    """Replay the stream; whenever a STOCKOUT_RISK alert fires, ask the agent for a proposal and
    approve it 2 hours later (the human). Returns [(approval_time, sku, qty)]."""
    eng, out = Engine(), []
    agent = Agent(eng)
    seen_alerts = 0
    for raw in events:
        eng.ingest(raw)
        for a in eng.alerts[seen_alerts:]:
            if a.kind == "STOCKOUT_RISK":
                for p in agent.propose(a.ts, only_sku=a.key[1]):
                    t = a.ts + timedelta(hours=2)
                    eng.ingest(agent.approve(p.id, "sim-planner", t))
                    out.append((t, p.sku, p.qty))
        seen_alerts = len(eng.alerts)
    return out


def daily_risk(events):
    """Replay the stream and record each open order's risk status at the start of every day."""
    eng, out, day = Engine(), {}, None
    for raw in events:
        ts = None
        if isinstance(raw, dict):
            try:
                ts = datetime.fromisoformat(str(raw.get("ts")))
            except ValueError:
                pass
        if ts is not None and (day is None or ts.date() > day):
            d = ts.date() if day is None else day + timedelta(days=1)
            while d <= ts.date():
                plan, _ = eng.plan(d)
                out[d] = {oid: pr["risk"] for oid, pr in plan.items()}
                d += timedelta(days=1)
            day = ts.date()
        eng.ingest(raw)
    return out


HORIZONS = (7, 5, 3)


def evaluate_seed(seed):
    sim = simulate(seed)
    eng = run(sim["events"])
    r = {}
    # ---- 2. trust
    r["replay_identical"] = run(sim["events"]).snapshot_hash() == eng.snapshot_hash()
    r["noise_has_no_effect"] = run(sim["clean"]).snapshot_hash() == eng.snapshot_hash()
    r["malformed_all_quarantined"] = len(eng.quarantine) == sim["injected_malformed"]
    ind = independent_on_hand(sim["clean"])
    r["independent_stock_match"] = all(abs(ind[s] - eng.on_hand[s]) < 1e-6 for s in MATERIALS)
    naive = NaiveEngine()
    for raw in sim["events"]:
        naive.ingest(raw)
    r["naive_stock_error"] = sum(abs(naive.on_hand[s] - eng.on_hand[s]) for s in MATERIALS) / \
        max(1.0, sum(abs(eng.on_hand[s]) for s in MATERIALS))
    agent, now = Agent(eng), sim["end"] - timedelta(hours=1)
    sentences = [x for role in ("planner", "buyer", "manager") for x in agent.briefing(role, now)]
    sentences += [(p.text, p.facts) for p in agent.propose(now)]
    r["grounded"] = (sum(Agent.grounded(t, f)[0] for t, f in sentences), len(sentences))
    # ---- 1a. injected problems
    used, r["problems"] = set(), []
    for t in sim["truth"]:
        hit = None
        for i, a in enumerate(eng.alerts):
            if (a.kind == t["alert"] and i not in used and t["ts"] - timedelta(hours=1) <= a.ts <= t["ts"] + timedelta(days=1)
                    and (t["match"] is None or t["match"] in a.message or t["match"] in str(a.key))):
                hit = i
                break
        if hit is not None:
            used.add(hit)
        lag = max(0.0, (eng.alerts[hit].ts - t["ts"]).total_seconds() / 3600) if hit is not None else None
        r["problems"].append((t["problem"], hit is not None, lag))
    r["false_problem_alerts"] = sum(1 for i, a in enumerate(eng.alerts) if a.kind in PROBLEM_KINDS and i not in used)
    # ---- 1b. order risk: is the order flagged LATE h days before its CRD? (prediction at a horizon)
    risk = daily_risk(sim["events"])
    r["horizon"] = {h: [] for h in HORIZONS}
    r["lead"], r["reactive"] = [], []
    for oid, o in sim["orders"].items():
        for h in HORIZONS:
            snap = risk.get(o["crd"] - timedelta(days=h), {})
            if oid in snap:
                r["horizon"][h].append((o["late"], snap[oid] == "LATE"))
        # reactive planner: only notices when the ship window opens and the material isn't there
        r["reactive"].append((o["late"], o["shipped"] is None or o["shipped"] > o["crd"] - timedelta(days=2)))
        if o["late"]:   # lead time = days before CRD from which the order was continuously LATE
            d, lead = o["crd"] - timedelta(days=1), 0
            while risk.get(d, {}).get(oid) == "LATE":
                lead, d = lead + 1, d - timedelta(days=1)
            r["lead"].append(lead)
    # ---- 3. outcomes (what-if)
    timeline = proposal_timeline(sim["events"])
    late_none = sum(o["late"] for o in sim["orders"].values())
    late_agent = sum(o["late"] for o in simulate(seed, extra_pos=timeline)["orders"].values())
    reactive_pos, done = [], set()
    for oid, o in sorted(sim["orders"].items(), key=lambda x: x[1]["crd"]):
        if o["late"]:
            for sku, _ in eng.orders[oid]["lines"]:
                if sku not in done:
                    qty = next((q for _, s, q in timeline if s == sku), MATERIALS[sku]["typical_qty"] * 2)
                    reactive_pos.append((datetime.combine(o["crd"], datetime.min.time()) - timedelta(days=2, hours=-16), sku, qty))
                    done.add(sku)
    late_react = sum(o["late"] for o in simulate(seed, extra_pos=reactive_pos)["orders"].values())
    r["outcome"] = (late_none, late_react, late_agent, len(sim["orders"]),
                    sum(q for *_, q in timeline), sum(q for *_, q in reactive_pos))
    return r


def ci(vals, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def prf(rows):
    tp = sum(1 for late, flag in rows if late and flag)
    fp = sum(1 for late, flag in rows if not late and flag)
    fn = sum(1 for late, flag in rows if late and not flag)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    results = [evaluate_seed(s) for s in range(1, a.seeds + 1)]
    n = len(results)
    print(f"Inventory evaluation on {n} simulated 30-day streams (seeds 1-{n})\n")

    print("2. TRUSTWORTHY NUMBERS")
    for k, label in [("replay_identical", "Replaying the same stream gives identical state"),
                     ("noise_has_no_effect", "Duplicates + malformed events change nothing (vs clean stream)"),
                     ("malformed_all_quarantined", "Every malformed event quarantined, none applied"),
                     ("independent_stock_match", "Stock equals an independent recomputation")]:
        print(f"  {label:66s} {sum(r[k] for r in results)}/{n} runs")
    errs = [r["naive_stock_error"] for r in results]
    print(f"  Without duplicate protection, stock would be off by {statistics.mean(errs):.1%} on average "
          f"(95% CI {ci(errs)[0]:.1%}-{ci(errs)[1]:.1%})")
    g = sum(r["grounded"][0] for r in results), sum(r["grounded"][1] for r in results)
    print(f"  Agent sentences whose every number is in the computed data: {g[0]}/{g[1]}\n")

    print("1a. INJECTED PROBLEMS DETECTED")
    by = defaultdict(list)
    for r in results:
        for name, ok, lag in r["problems"]:
            by[name].append((ok, lag))
    for name, v in by.items():
        lags = [l for ok, l in v if ok]
        print(f"  {name:18s} detected {sum(ok for ok, _ in v)}/{len(v)}   median lag "
              f"{statistics.median(lags) if lags else float('nan'):.1f} h")
    fa = [r["false_problem_alerts"] for r in results]
    print(f"  False problem alerts per 30-day run: mean {statistics.mean(fa):.2f}\n")

    print("1b. PREDICTING WHICH ORDERS MISS THEIR CRD (flag = projected LATE)")
    rx = [x for r in results for x in r["reactive"]]
    print(f"  {len(rx)} orders, {sum(l for l, _ in rx)} actually late")
    for h in HORIZONS:
        rows = [x for r in results for x in r["horizon"][h]]
        p, rc, f = prf(rows)
        print(f"  Our system, {h} days before CRD   ({len(rows):3d} orders)  precision {p:.2f}  recall {rc:.2f}  F1 {f:.2f}")
    p, rc, f = prf(rx)
    print(f"  Reactive planner, 2 days before CRD ({len(rx):3d} orders)  precision {p:.2f}  recall {rc:.2f}  F1 {f:.2f}")
    leads = [x for r in results for x in r["lead"]]
    print(f"  Truly late orders: continuously flagged LATE a median {statistics.median(leads):.0f} days before CRD "
          f"({sum(1 for x in leads if x >= 3)}/{len(leads)} at least 3 days ahead)\n")

    print("3. PLANNER OUTCOME (what-if, simulated)")
    o = [r["outcome"] for r in results]
    tot = sum(x[3] for x in o)
    for label, i in [("No extra action", 0), ("Reactive planner orders on ship day", 1),
                     ("Agent proposals approved after 2 h", 2)]:
        vals = [x[i] / x[3] for x in o]
        lo, hi = ci(vals)
        print(f"  {label:40s} late orders {sum(x[i] for x in o):4d}/{tot}  ({statistics.mean(vals):.1%}, 95% CI {lo:.1%}-{hi:.1%})")
    print(f"  Extra material ordered: agent {sum(x[4] for x in o):.0f} units, reactive {sum(x[5] for x in o):.0f} units")


if __name__ == "__main__":
    main()
