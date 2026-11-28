"""Data structures shared by every module. Read this file first."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Interpretation:
    id: str                 # stable label, e.g. "bank.finance" -- the dataset uses the same ids
    paraphrase: str         # a disambiguated rewrite a human can read
    cues: List[str]         # words whose presence in the sentence/context supports this reading
    prior: float = 0.5      # how common this reading is before seeing any evidence
    label: str = ""         # short option text for the clarification question

    def __post_init__(self):
        self.label = self.label or self.paraphrase


@dataclass
class Ambiguity:
    type: str               # lexical | referential | structural | scope | semantic | pragmatic
    trigger: str            # the ambiguous word/phrase as it appears in the text
    start: int              # character offsets of the trigger in the input text
    end: int
    interpretations: List[Interpretation]
    probs: List[float] = field(default_factory=list)   # filled by the scorer
    evidence: List[List[str]] = field(default_factory=list)  # cue words found, per interpretation

    @property
    def best(self) -> int:
        return max(range(len(self.probs)), key=lambda i: self.probs[i])

    @property
    def confidence(self) -> float:
        return max(self.probs) if self.probs else 0.0


@dataclass
class Analysis:
    text: str
    context: str
    ambiguities: List[Ambiguity]
    action: str                         # PROCEED | RESOLVE | ASK
    question: Optional[str] = None      # clarification question when action == ASK
    chosen: dict = field(default_factory=dict)   # trigger index -> interpretation id
    explanation: List[str] = field(default_factory=list)
