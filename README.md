# Ambiguity Resolver - starter

Detect -> score with context -> decide (PROCEED / RESOLVE / ASK) -> clarify -> update.
CPU only, no API keys.

## Setup (Windows PowerShell shown; macOS/Linux use `source .venv/bin/activate`)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python -m pytest -q                                   # 7 tests should pass

## Try it

    streamlit run app/streamlit_app.py
    python -m eval.run_eval data/dev_seed.jsonl --tau 0.65   # works out of the box

## Build your own data (data/test.jsonl does NOT exist until your team writes it)

    python -m tools.add_items --ids                              # list of allowed reading ids
    python -m tools.add_items data/dev.jsonl  --annotator B --prefix d    # dev items (anyone)
    python -m tools.add_items data/test.jsonl --annotator C              # test items (person C only,
                                                                         #  never opens lexicon.json)
    python -m tools.add_items data/test.jsonl --blind-label B           # second person labels blind
    python -m eval.agreement  data/test.jsonl --other label_B           # Cohen's kappa + disagreements
    python -m eval.check_data data/test.jsonl --against data/dev.jsonl  # format + leakage check

## Evaluate

    python -m eval.run_eval data/dev.jsonl --sweep            # pick beta/tau on DEV only
    git tag frozen-v1                                         # freeze before touching test
    python -m eval.run_eval data/test.jsonl --tau 0.65 --beta 2.0   # run ONCE on test

data/dev_seed.jsonl is a 48-item seed written alongside the code: development only, NOT evidence.

## Independent detection check on AmbiEnt (linguist-labelled, CC BY 4.0)

    git clone --depth 1 https://github.com/alisawuffles/ambient.git
    python -m eval.external_ambient ambient/AmbiEnt/test.jsonl --categories ambient/AmbiEnt/analysis/category_annotations.jsonl

Detection only (AmbiEnt readings don't map to our reading ids). Cite: Liu et al., EMNLP 2023.

## Integration: Smart Inventory Intelligence (tab "Smart inventory (integration)")

The inventory engine turns a stream of events into numbers; the ambiguity pipeline turns a planner's
vague command into the right purchase order.

    alerts warn the planner  ->  planner types "restock the low items"  ->  ambiguity pipeline:
        WHICH items?  (below safety after incoming+orders / on the shelf / only those holding up orders)
        HOW MUCH?     (back to safety stock / also cover demand until the next delivery)
    -> asks ONLY if those meanings give different POs (the alert being replied to is used as context)
    -> PENDING proposal, every number checked -> a named person approves -> PO event -> email drafted, not sent

* inventory/engine.py   net availability = on hand + incoming - allocated; earliest-CRD-first allocation;
                        projected ship date vs CRD; duplicates skipped, malformed events quarantined; alerts
* inventory/agent.py    role briefings, PO proposals behind approval, grounding check, planner command box
* data/lexicon_inventory.json   inventory word list: "order" (customer vs purchase), vague phrases
                                "the low items" and "restock" with their readings and clue words
* data/inventory/commands.jsonl 26 planner commands with intended meaning (written by us: development evidence)

    streamlit run app/streamlit_app.py
    python -m eval.command_eval --show       # commands: correct POs, questions asked, unneeded/missed questions
    python -m eval.inventory_eval --seeds 20 # early detection, trustworthy numbers, planner outcome
