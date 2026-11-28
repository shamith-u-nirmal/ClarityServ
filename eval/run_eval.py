"""Run every system on a JSONL split and report metrics with 95% bootstrap CIs.

usage: python -m eval.run_eval data/dev_seed.jsonl            # one split
       python -m eval.run_eval data/dev_seed.jsonl --sweep    # tau sweep (DEV ONLY)
"""
import argparse
import csv
import json
import math
from pathlib import Path

from ambires.pipeline import Resolver
from ambires.scorer import CueScorer
from eval.metrics import bootstrap_ci, brier, ece, mcnemar_exact, paired_bootstrap_diff, prf, rate


class PriorScorer(CueScorer):
    """Ignores all evidence: probabilities are just the priors (used by baselines)."""
    def __init__(self):
        super().__init__(beta=0.0)


def systems(tau: float, beta: float):
    return {
        "B1_never_ask": Resolver(PriorScorer(), tau=0.0),      # silent guess, most common reading
        "B2_always_ask": Resolver(PriorScorer(), tau=1.01),    # ask whenever a trigger fires
        "B3_no_context": None,                                  # proposed system, context hidden
        "PROPOSED": Resolver(CueScorer(beta), tau=tau),
    }


def expand(items):
    """An ASK item is genuinely open, so we test it once per plausible intent.
    A silent guess can then be right for at most one of the intents; asking is right for all."""
    out = []
    for it in items:
        if it["gold_label"] == "ASK" and it.get("plausible"):
            out += [{**it, "id": f'{it["id"]}#{g}', "gold_interpretation": g} for g in it["plausible"]]
        else:
            out.append(it)
    return out


def overlaps(amb, text, span):
    if not span:
        return False
    s = text.find(span)
    return s >= 0 and amb.start < s + len(span) and s < amb.end


def run_item(sys, item, hide_context=False, max_turns=3):
    text, ctx = item["text"], "" if hide_context else item["context"]
    a = sys.analyze(text, ctx)
    first_action, questions = a.action, 0
    while a.action == "ASK" and questions < max_turns:
        questions += 1
        k = min((j for j in range(len(a.ambiguities)) if j not in a.chosen),
                key=lambda j: a.ambiguities[j].confidence)
        amb = a.ambiguities[k]
        order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
        ids = [amb.interpretations[i].id for i in order]
        # Simulated user: answers with the gold reading if it is offered, else the first option.
        letter = "ABC"[ids.index(item["gold_interpretation"])] if item["gold_interpretation"] in ids else "A"
        a = sys.update(a, letter)
    # Which detected ambiguity matches the gold one (by id first, then by span)?
    final, conf = None, None
    for k, amb in enumerate(a.ambiguities):
        ids = [i.id for i in amb.interpretations]
        if item["gold_interpretation"] in ids or overlaps(amb, text, item["gold_span"]):
            final, conf = a.chosen.get(k), amb.confidence
            break
    if item["gold_label"] == "UNAMBIGUOUS" and final is None:
        correct = True                 # nothing forced on a clear sentence
    else:
        correct = final == item["gold_interpretation"]
    span_hit = any(overlaps(amb, text, item["gold_span"]) for amb in a.ambiguities)
    return {"id": item["id"], "first_action": first_action, "questions": questions,
            "final": final, "correct": correct, "span_hit": span_hit,
            "conf": conf, "asked": first_action == "ASK"}


def evaluate(name, sys, data, tau, beta=2.0, lam=0.25):
    hide = name == "B3_no_context"
    sys = sys or Resolver(CueScorer(beta), tau=tau)
    rows = [dict(run_item(sys, it, hide_context=hide), **{"gold_label": it["gold_label"],
            "isolated_ambiguous": sys.ambiguous_in_isolation(it["text"])}) for it in data]
    g_amb = [r["gold_label"] != "UNAMBIGUOUS" for r in rows]
    det = prf(g_amb, [r["isolated_ambiguous"] for r in rows])
    not_ask = [r for r in rows if r["gold_label"] != "ASK"]
    ask = [r for r in rows if r["gold_label"] == "ASK"]
    resolvable = [r for r in rows if r["gold_label"] == "RESOLVE"]
    silent = [r for r in rows if not r["asked"] and r["conf"] is not None]
    res = {
        "system": name, "n": len(rows),
        "det_precision": det["precision"], "det_recall": det["recall"], "det_f1": det["f1"],
        "span_hit": rate([r["span_hit"] for r, g in zip(rows, g_amb) if g]),
        "unnecessary_clar_rate": rate([r["asked"] for r in not_ask]),
        "missed_clar_rate": rate([not r["asked"] for r in ask]),
        "context_resolution_acc": rate([(not r["asked"]) and r["correct"] for r in resolvable]),
        "end_to_end_acc": rate([r["correct"] for r in rows]),
        "questions_per_item": sum(r["questions"] for r in rows) / len(rows),
        "acc_without_asking": rate([r["correct"] and not r["asked"] for r in rows]),
        "ece_silent": ece([r["conf"] for r in silent], [r["correct"] for r in silent]) if silent else math.nan,
        "brier_silent": brier([r["conf"] for r in silent], [r["correct"] for r in silent]) if silent else math.nan,
    }
    # utility = accuracy minus a declared price per question (lam). Report lam explicitly.
    util = lambda s: rate([r["correct"] for r in s]) - lam * sum(r["questions"] for r in s) / len(s)
    res["utility"] = util(rows)
    lo, hi = bootstrap_ci(rows, util)
    res["utility_ci"] = f"[{lo:.2f}, {hi:.2f}]"
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    split = Path(args.split)
    if not split.exists():
        raise SystemExit(f"{split} not found. The test set is written by your team: "
                         f"python -m tools.add_items {split} --annotator C   (see README)")
    data = expand([json.loads(l) for l in split.read_text(encoding="utf-8-sig").splitlines() if l.strip()])
    out = Path(args.out); out.mkdir(exist_ok=True)

    if args.sweep:   # choose tau on DEV, then freeze it before touching TEST
        with open(out / "tau_sweep.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["beta", "tau", "end_to_end_acc", "questions_per_item", "unnecessary_clar_rate", "utility"])
            for b in [1.0, 1.5, 2.0, 2.5, 3.0]:
                for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
                    r, _ = evaluate("PROPOSED", Resolver(CueScorer(b), tau=t), data, t)
                    w.writerow([b, t] + [round(r[k], 3) for k in
                               ["end_to_end_acc", "questions_per_item", "unnecessary_clar_rate", "utility"]])
                    print(f"beta={b} tau={t:.2f} e2e={r['end_to_end_acc']:.3f} "
                          f"q/item={r['questions_per_item']:.2f} UCR={r['unnecessary_clar_rate']:.2f} "
                          f"utility={r['utility']:.3f}")
        return

    results, per_item = [], {}
    for name, sys in systems(args.tau, args.beta).items():
        r, rows = evaluate(name, sys, data, args.tau, args.beta)
        results.append(r); per_item[name] = rows
    for r, name in zip(results, per_item):     # utility sensitivity to the price of a question
        rows = per_item[name]
        acc, q = rate([x["correct"] for x in rows]), sum(x["questions"] for x in rows) / len(rows)
        r.update({f"utility_lam{l}": acc - l * q for l in (0.1, 0.5)})
    for r in results:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
    prop = [r["correct"] for r in per_item["PROPOSED"]]
    util = lambda s: rate([r["correct"] for r in s]) - 0.25 * sum(r["questions"] for r in s) / len(s)
    for b in ["B1_never_ask", "B2_always_ask", "B3_no_context"]:
        print(f"McNemar PROPOSED vs {b}:", mcnemar_exact(prop, [r["correct"] for r in per_item[b]]))
        d, lo, hi = paired_bootstrap_diff(per_item["PROPOSED"], per_item[b], util)
        print(f"  utility difference = {d:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
    with open(out / "errors_PROPOSED.jsonl", "w", encoding="utf-8") as f:   # every failure, for error analysis
        for it, r in zip(data, per_item["PROPOSED"]):
            if not r["correct"] or (r["asked"] and it["gold_label"] != "ASK"):
                f.write(json.dumps({**it, **r}) + "\n")


if __name__ == "__main__":
    main()
