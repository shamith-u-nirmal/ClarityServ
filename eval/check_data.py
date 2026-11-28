"""Check a JSONL split for mistakes before you evaluate.

python -m eval.check_data data/test.jsonl --against data/dev.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ambires.readings import is_valid

REQUIRED = ["id", "text", "context", "gold_label", "amb_type", "gold_span", "gold_interpretation"]


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--against", help="another split; flags shared sentences (data leakage)")
    a = ap.parse_args()
    items, problems = load(a.file), []
    for n, it in enumerate(items, 1):
        where = f"line {n} ({it.get('id', '?')})"
        missing = [k for k in REQUIRED if k not in it]
        if missing:
            problems.append(f"{where}: missing {missing}")
            continue
        if it["gold_label"] not in {"UNAMBIGUOUS", "RESOLVE", "ASK"}:
            problems.append(f"{where}: bad gold_label {it['gold_label']}")
        if it["gold_label"] != "UNAMBIGUOUS" and it["gold_span"] not in it["text"]:
            problems.append(f"{where}: gold_span not found in text")
        if it["gold_label"] == "RESOLVE" and not it["context"]:
            problems.append(f"{where}: RESOLVE item has no context")
        if it["gold_label"] == "ASK" and len(it.get("plausible", [])) < 2:
            problems.append(f"{where}: ASK item needs 2+ ids in 'plausible'")
        g = it["gold_interpretation"]
        if g and it["amb_type"] != "other" and not is_valid(g):
            problems.append(f"{where}: unknown reading id {g}")
    dup = [k for k, v in Counter(i["id"] for i in items).items() if v > 1]
    if dup:
        problems.append(f"duplicate ids: {dup}")
    if a.against:
        other = {i["text"].strip().lower() for i in load(a.against)}
        shared = sorted({i["text"] for i in items if i["text"].strip().lower() in other})
        if shared:
            problems.append(f"{len(shared)} sentence(s) also appear in {a.against} (leakage): {shared[:5]}")
    print(f"{len(items)} items")
    print("labels:", dict(Counter(i.get("gold_label") for i in items)))
    print("types: ", dict(Counter(i.get("amb_type") for i in items)))
    print("\n".join(problems) if problems else "OK: no problems found")


if __name__ == "__main__":
    main()
