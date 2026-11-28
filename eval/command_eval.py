"""Evaluate the planner command box ("restock the low items", "buy more paint", "check the order").

Each command in data/inventory/commands.jsonl says what the planner MEANT (intended readings) and
whether a careful human would need to ask (should_ask). A simulated planner answers questions with
the intended reading. A command is correct when the purchase orders proposed (material + quantity)
equal the ones the intended readings give under the documented rules, or, for "order" questions,
when the system picked the intended meaning.

Systems:
  PROPOSED       the ambiguity pipeline (tau = 0.65): asks only when unsure AND the readings differ
  NEVER_ASK      same scorer, always takes its best guess (tau = 0)
  ALWAYS_ASK     asks about every vague phrase it detects (tau > 1)
  DEFAULTS_ONLY  what a plain dashboard does: fixed defaults, ignores the words (beta = 0, never asks)

    python -m eval.command_eval
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from ambires.clarify import LETTERS
from inventory.agent import Agent, Assistant
from inventory.engine import load_events, run

ROOT = Path(__file__).parent.parent
SYSTEMS = {"PROPOSED": (0.65, 2.0), "NEVER_ASK": (0.0, 2.0), "ALWAYS_ASK": (1.01, 2.0), "DEFAULTS_ONLY": (0.0, 0.0)}


def prefix(events, cutoff):
    out = []
    for e in events:
        if isinstance(e, dict):
            try:
                if datetime.fromisoformat(str(e.get("ts"))) >= cutoff:
                    break
            except ValueError:
                pass
        out.append(e)
    return out


def gold_outcome(eng, item, now):
    """Proposals the planner wanted, computed with the documented restock rules."""
    a = Assistant(eng, Agent(eng))
    a.now = now
    want = item["intended"]
    sure, _ = a.mentioned(item["text"])
    skus = [want["sku"]] if "sku" in want else sorted(sure)
    if not skus and "scope" in want:
        skus = dict((r["id"], v) for r, v in a.low_sets())[want["scope"]]
    qty = a.explicit_qty(item["text"])
    out = set()
    for s in skus:
        q = qty if qty is not None else a.agent.restock_qty(s, want.get("quantity", "qty:min"), now)[0]
        if q > 0:
            out.add((s, int(round(q))))
    return out


def run_item(eng, item, now, tau, beta):
    a = Assistant(eng, Agent(eng), tau=tau, beta=beta)
    an = a.ask(item["text"], item["context"], now)
    questions = 0
    while an.action == "ASK" and questions < 5:
        k = min((i for i in range(len(an.ambiguities)) if i not in an.chosen),
                key=lambda i: an.ambiguities[i].confidence)
        amb = an.ambiguities[k]
        order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
        ids = [amb.interpretations[i].id for i in order]
        targets = set(item["intended"].values()) | {f"sku:{item['intended'].get('sku')}"}
        pick = next((n for n, i in enumerate(ids) if i in targets), 0)
        an = a.reply(an, LETTERS[pick])
        questions += 1
    a.last_proposals = []
    text, facts = a.respond(an, now)
    chosen = set(an.chosen.values())
    if "order" in item["intended"]:
        correct = item["intended"]["order"] in chosen
    else:
        got = {(p.sku, int(round(p.qty))) for p in a.last_proposals}
        correct = got == gold_outcome(eng, item, now)
    grounded, _ = Agent.grounded(text, facts)
    return {"id": item["id"], "questions": questions, "asked": questions > 0, "correct": correct,
            "grounded": grounded, "reply": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=str(ROOT / "data/inventory/commands.jsonl"))
    ap.add_argument("--stream", default=str(ROOT / "data/inventory/demo_stream.jsonl"))
    ap.add_argument("--show", action="store_true", help="print each command and the PROPOSED reply")
    a = ap.parse_args()
    items = [json.loads(l) for l in Path(a.file).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    events = load_events(a.stream)
    engines = {}
    for it in items:
        if it["day"] not in engines:
            now = datetime(2026, 12, 1) + timedelta(days=it["day"] - 1, hours=12)
            engines[it["day"]] = (run(prefix(events, now)), now)
    n_ask = sum(it["should_ask"] for it in items)
    print(f"{len(items)} commands ({n_ask} need a question, {len(items) - n_ask} do not)\n")
    print(f"{'system':<15}{'correct POs':>12}{'questions/cmd':>15}{'unneeded Q':>12}{'missed Q':>10}"
          f"{'grounded':>10}{'utility':>9}")
    for name, (tau, beta) in SYSTEMS.items():
        rows = [run_item(*engines[it["day"]][:1], it, engines[it["day"]][1], tau, beta) for it in items]
        acc = sum(r["correct"] for r in rows) / len(rows)
        q = sum(r["questions"] for r in rows) / len(rows)
        no_need = [r for r, it in zip(rows, items) if not it["should_ask"]]
        need = [r for r, it in zip(rows, items) if it["should_ask"]]
        ucr = sum(r["asked"] for r in no_need) / max(1, len(no_need))
        mcr = sum(not r["asked"] for r in need) / max(1, len(need))
        gr = sum(r["grounded"] for r in rows) / len(rows)
        print(f"{name:<15}{acc:>12.3f}{q:>15.2f}{ucr:>12.3f}{mcr:>10.3f}{gr:>10.3f}{acc - 0.25 * q:>9.3f}")
        if a.show and name == "PROPOSED":
            for r, it in zip(rows, items):
                print(f"   {'OK ' if r['correct'] else 'BAD'} {it['id']} Q={r['questions']} {it['text']!r}: {r['reply'][:140]}")
    print("\nutility = correct - 0.25 x questions (a question costs a quarter of a wrong PO)")


if __name__ == "__main__":
    main()
