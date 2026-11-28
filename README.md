# ClarityServ: Ambiguity Resolver + Smart Inventory

**Finds ambiguity in a sentence, uses context to resolve it, and asks a short clarifying question only when it has to.**
It works on everyday English, and on vague planner commands in a factory inventory system.

> *"I went to the bank. I need money."* → resolved to the money bank, no question asked
> *"John told Bill he won."* → asks: who does "he" refer to, (A) John or (B) Bill?
> *"restock the low items"* → asks **which items** and **how much**, but only if the answers would change the purchase order

Runs on a laptop CPU. No GPU, no API keys, no internet needed after setup.

Built for **Problem #6: Ambiguity Identification and Resolution in Natural Language**, with an integration for
the **Smart Inventory Intelligence** problem.

<img width="1917" height="912" alt="Screenshot 2026-11-29 005440" src="https://github.com/user-attachments/assets/294c2bb1-c190-4ba5-9f03-8b9b4152efc1" />
<img width="1920" height="1080" alt="Screenshot 2026-11-29 005558" src="https://github.com/user-attachments/assets/ca05ea8c-32cd-45f0-9989-b5ae09a951c5" />




---

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Smart Inventory integration](#smart-inventory-integration)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Credits](#credits)

---

## How it works

Every sentence goes through the same five steps:

| Step | What happens | File |
|---|---|---|
| **Detect** | Six detectors look for six kinds of ambiguity (below) | `ambires/detectors.py` |
| **Score** | Each reading gets `log(prior) + beta x (clue words found)`, turned into probabilities with softmax | `ambires/scorer.py` |
| **Decide** | If the best reading's probability is at least `tau` (default 0.65), resolve; otherwise ask | `ambires/pipeline.py` |
| **Clarify** | Builds a short multiple-choice question from the readings | `ambires/clarify.py` |
| **Update** | Applies the user's answer (a letter or free text) and moves on | `ambires/pipeline.py` |

<img width="1186" height="962" alt="WhatsApp Image 2026-11-27 at 6 56 44 PM" src="https://github.com/user-attachments/assets/49451aee-b75f-4f9b-b81b-58f580e755c1" />


**Six kinds of ambiguity detected**

| Type | Example | The question |
|---|---|---|
| Lexical (word meaning) | *I sat by the bank.* | river bank or money bank? |
| Referential (pronoun) | *John told Bill he won.* | who won? |
| PP-attachment | *I saw the man with the telescope.* | who had the telescope? |
| Scope | *Every student read a book.* | one book for all, or one each? |
| Reciprocal | *John and Mary got married.* | to each other? |
| Temporal (vague time) | *Let's meet next Friday.* | which Friday? |

Context matters: the same sentence can be ambiguous alone but clear with context. The scorer reads
clue words from the sentence **and** the context, so *"I went to the bank."* followed by *"I need money."*
is resolved without a question.

Two settings control the behaviour:
- `tau`: how sure the system must be before it acts without asking. Higher means more questions.
- `beta`: how much one clue word counts. Higher means context decides faster.

---

## Quick start

Needs **Python 3.10 or newer**.

```bash
git clone <https://github.com/shamith-u-nirmal/ClarityServ>
cd ambires-starter

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm

python -m pytest -q        # 17 tests should pass
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501.

<details>
<summary>Windows: "running scripts is disabled on this system"</summary>

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Then activate the virtual environment again.
</details>

---

## Using the app

The app has four tabs:

| Tab | What you can do |
|---|---|
| **Analyze** | Type a sentence (and optional context), see what was detected, the probability of each reading, and answer the clarifying question |
| **Evaluation** | Run the evaluation on a data file, compare with the baselines, try different `tau` and `beta` |
| **How it works** | A short explanation of the pipeline |
| **Smart inventory (integration)** | The inventory system described below |

---

## Smart Inventory integration

A manufacturer must ship each order by its **Customer Request Date (CRD)**. This tab reads a stream of
inventory and order events, warns planners early, and turns their vague commands into the exact purchase
order they meant. **Nothing is ordered until a named person approves it.**
<img width="1920" height="1080" alt="Screenshot 2026-11-29 005535" src="https://github.com/user-attachments/assets/4179470c-f223-4184-894e-255ad2764a8d" />


```mermaid
flowchart LR
    S[Event stream<br/>stock, POs, orders] --> E[Inventory engine<br/>net stock, CRD risk]
    E --> AL[Early alert<br/>low stock warning]
    AL --> P[Planner command<br/>restock the low items]
    P --> AP[Ambiguity pipeline<br/>which items? how much?]
    AP --> PR[PENDING proposal]
    PR --> H[Person approves]
    H --> PO[PO created<br/>email drafted, not sent]
    PO -. new event .-> S
```

**What the engine computes** (rules documented in `inventory/engine.py`)

- **Net availability** = on hand + incoming − allocated
- **Allocation:** earliest CRD first; stock on hand first, then incoming POs by arrival date
- **Projected ship date** for every order, and whether it is OK, AT RISK (2 days of slack or less) or LATE
- **Alerts:** stock-out risk, low stock, order risk, supplier delay, demand spike, stock-count mismatch,
  data feed gone quiet, broken data
- **Robust data:** duplicate events are skipped, broken events are quarantined, and a replay always
  gives the same numbers

**Where the ambiguity pipeline comes in.** *"Restock the low items"* has two vague parts:

| Phrase | Possible meanings |
|---|---|
| "the low items" | below safety stock after counting deliveries and orders · physically low on the shelf · only the items holding up customer orders |
| "restock" | just back to safety stock · enough to last until the next delivery |

The system works out what each meaning would order, using the live numbers. **If the meanings give the
same order, it doesn't ask.** If they differ, it uses clue words ("just the minimum", "for the late
orders") and the alert being replied to as context. It asks only if it is still unsure, and the
options list the real material names.

**Try it:** open the tab, set the day slider to **20**, type an approver name, then send
`restock the low items`. Send it again while replying to a low-stock alert, and see that it no longer
asks which items.

---

## Evaluation

```bash
python -m eval.run_eval data/dev_seed.jsonl --tau 0.65     # ambiguity pipeline vs baselines
python -m eval.command_eval --show                         # inventory commands
python -m eval.inventory_eval --seeds 20                   # inventory engine
```

<img width="1920" height="1080" alt="Screenshot 2026-11-29 005655" src="https://github.com/user-attachments/assets/c2eb5a8b-e7cf-4812-aadf-118698a246e4" />


**Ambiguity pipeline** (61 cases from the 48-item dev set; each ASK item counted once per reading)

| System | Accuracy | Questions per item | Unneeded questions | Utility |
|---|---|---|---|---|
| **Ours** | **98.4%** | **0.51** | **20%** | **0.857** [0.82, 0.90] |
| Never ask | 59.0% | 0 | 0% | 0.590 |
| Always ask | 100% | 0.90 | 83% | 0.775 |
| Ignore context | 98.4% | 0.75 | 63% | 0.795 |

Utility = accuracy − 0.25 × questions per item, so a question costs a quarter of a wrong answer.
95% confidence intervals come from a bootstrap. Using context resolves 100% of the cases that context
can settle, compared with 6% when context is ignored.

**Inventory commands** (26 planner commands, 12 of which need a question)

| System | Right purchase orders | Questions per command | Unneeded questions |
|---|---|---|---|
| **Ours** | **100%** | **0.62** | **0%** |
| Never ask | 81% | 0 | 0% |
| Always ask | 100% | 1.46 | 86% |
| Fixed defaults | 46% | 0 | 0% |

**Inventory engine** (20 simulated 30-day streams, 751 orders)

- All 5 kinds of injected problem detected in 20 of 20 runs, with 0.05 false alerts per run
- Orders that will miss their CRD, predicted 5 days ahead: precision 0.90, recall 0.86
- Same numbers on every replay, even with duplicate and broken events mixed in
- Every number in the agent's sentences is checked against the data: 166 of 166 grounded
- If the agent's proposals are approved within 2 hours, late orders drop from 8.5% to 2.5%; the cost is
  ordering more material early

> **Honest note:** the dev set and the 26 commands were written by us alongside the code. They show the
> system works as designed, not how it does on unseen data. See [Limitations](#limitations).

**Evaluating on your own test set**

```bash
python -m tools.add_items data/test.jsonl --annotator C            # write test items
python -m tools.add_items data/test.jsonl --blind-label B          # a second person labels blind
python -m eval.agreement data/test.jsonl --other label_B           # Cohen's kappa
python -m eval.run_eval data/dev.jsonl --sweep                     # tune tau/beta on DEV only
python -m eval.run_eval data/test.jsonl --tau 0.65 --beta 2.0      # run ONCE on test
```

---

## Project structure

```
ambires/                  the ambiguity pipeline
  detectors.py            six detectors (spaCy en_core_web_sm)
  scorer.py               clue-word scorer
  pipeline.py             detect -> score -> decide -> update
  clarify.py              question templates and answer parsing
  schema.py, readings.py  data classes and allowed reading ids
inventory/                Smart Inventory integration
  engine.py               event replay, net availability, allocation, CRD risk, alerts
  agent.py                briefings, PO proposals, approval gate, command box
  simulate.py             random event streams for testing
app/
  streamlit_app.py        the web app
  inventory_tab.py        the inventory tab
data/
  lexicon.json            word meanings and clue words (10 words)
  lexicon_inventory.json  inventory words and vague phrases
  dev_seed.jsonl          48 development sentences
  inventory/              demo event stream, materials, 26 test commands
eval/                     evaluation scripts (metrics, baselines, AmbiEnt, inventory)
tools/add_items.py        write and blind-label test items
tests/                    17 automatic tests
```

---

## Limitations

- **The word list is small.** Word-meaning ambiguity only covers the 10 words in `data/lexicon.json`.
  On AmbiEnt, an independent set of 3,068 sentences labelled by linguists, our detectors catch only
  2.9% of the ambiguous sentences. Most of that set's ambiguity is about meaning and intent, which word
  lists and grammar rules cannot see.
- **Our own test data.** The dev set and inventory commands were written alongside the code. A blind
  test set written and labelled by other people is the next step.
- **Simulated inventory data.** The event stream is generated, not taken from a real factory.
- **English only.** The grammar detectors rely on spaCy's English model.

---

## Credits

- [spaCy](https://spacy.io) for tokens, part-of-speech tags and dependency parsing
- [Streamlit](https://streamlit.io) for the web app
- [AmbiEnt](https://github.com/alisawuffles/ambient) (Liu et al., EMNLP 2023, CC BY 4.0) for the
  independent detection check

<!-- Team: add your names here -->
