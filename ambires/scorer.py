"""Stage 2: turn evidence (sentence + context) into a probability for each reading.

score_i = log(prior_i) + beta * evidence_i      p = softmax(score)

CueScorer   -> evidence_i = number of tokens matching a cue word of reading i (transparent, no download)
EmbedScorer -> evidence_i = cosine(evidence text, paraphrase_i) (optional upgrade, ~90 MB model)
"""
import math
from typing import List

from .detectors import NLP
from .schema import Ambiguity


def softmax(xs: List[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def evidence_text(text: str, amb: Ambiguity, context: str) -> str:
    """Everything except the trigger itself: the rest of the sentence plus the context."""
    return f"{context} {text[:amb.start]} {text[amb.end:]}".strip()


class CueScorer:
    def __init__(self, beta: float = 2.0):
        self.beta = beta

    def score(self, text: str, amb: Ambiguity, context: str = "") -> Ambiguity:
        doc = NLP(evidence_text(text, amb, context).lower())
        logits, evidence = [], []
        for interp in amb.interpretations:
            cues = set(interp.cues)
            hits = [t.text for t in doc if t.lemma_ in cues or t.text in cues]   # repeats count
            evidence.append(hits)
            logits.append(math.log(interp.prior) + self.beta * len(hits))
        amb.probs, amb.evidence = softmax(logits), evidence
        return amb


class EmbedScorer:
    """Optional. Needs: pip install sentence-transformers (downloads the model once)."""

    def __init__(self, beta: float = 12.0, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model, self.beta = SentenceTransformer(model), beta

    def score(self, text: str, amb: Ambiguity, context: str = "") -> Ambiguity:
        ev = evidence_text(text, amb, context)
        cands = [f"{i.paraphrase}. {' '.join(i.cues)}" for i in amb.interpretations]
        vecs = self.model.encode([ev] + cands, normalize_embeddings=True)
        sims = [float(vecs[0] @ v) for v in vecs[1:]]
        amb.probs = softmax([math.log(i.prior) + self.beta * s
                             for i, s in zip(amb.interpretations, sims)])
        amb.evidence = [[f"sim={s:.2f}"] for s in sims]
        return amb
