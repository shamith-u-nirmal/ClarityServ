"""Stage 3 + glue: detect -> score -> decide (PROCEED / RESOLVE / ASK) -> update."""
from .clarify import make_question, parse_answer
from .detectors import detect
from .schema import Analysis
from .scorer import CueScorer


class Resolver:
    def __init__(self, scorer=None, tau: float = 0.75, detector=None):
        self.scorer = scorer or CueScorer()
        self.detector = detector or detect   # swap in domain detectors (see inventory/agent.py)
        self.tau = tau          # confidence needed to resolve without asking (tuned on DEV only)

    def analyze(self, text: str, context: str = "") -> Analysis:
        ambs = [self.scorer.score(text, a, context) for a in self.detector(text)]
        if not ambs:
            return Analysis(text, context, [], "PROCEED",
                            explanation=["No ambiguity pattern matched."])
        expl = [f'{a.type} "{a.trigger}": ' +
                ", ".join(f"{i.id}={p:.2f}" for i, p in zip(a.interpretations, a.probs)) +
                f"  evidence={a.evidence}" for a in ambs]
        chosen = {k: a.interpretations[a.best].id for k, a in enumerate(ambs) if a.confidence >= self.tau}
        unsure = [k for k, a in enumerate(ambs) if a.confidence < self.tau]
        if not unsure:
            return Analysis(text, context, ambs, "RESOLVE", chosen=chosen,
                            explanation=expl + [f"All confidences >= tau={self.tau}: resolved."])
        k = min(unsure, key=lambda j: ambs[j].confidence)       # ask about the least certain one
        return Analysis(text, context, ambs, "ASK", question=make_question(ambs[k]), chosen=chosen,
                        explanation=expl + [f"Confidence {ambs[k].confidence:.2f} < tau={self.tau}: ask."])

    def ambiguous_in_isolation(self, text: str) -> bool:
        """Detection decision on the sentence alone (used for detection P/R/F1)."""
        return self.analyze(text, "").action == "ASK"

    def update(self, analysis: Analysis, answer: str) -> Analysis:
        """Apply the user's clarification to the least-certain ambiguity."""
        unsure = [k for k, a in enumerate(analysis.ambiguities)
                  if k not in analysis.chosen]
        k = min(unsure, key=lambda j: analysis.ambiguities[j].confidence)
        picked = parse_answer(analysis.ambiguities[k], answer, self.scorer)
        if picked is None:
            analysis.explanation.append(f'Could not map answer "{answer}"; asking again.')
            return analysis
        analysis.chosen[k] = picked
        analysis.explanation.append(f'User answer "{answer}" -> {picked}.')
        remaining = [j for j in unsure if j not in analysis.chosen]
        if remaining:
            j = min(remaining, key=lambda i: analysis.ambiguities[i].confidence)
            analysis.question = make_question(analysis.ambiguities[j])
        else:
            analysis.action, analysis.question = "RESOLVE", None
        return analysis
