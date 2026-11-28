"""Demo UI.  Run:  streamlit run app/streamlit_app.py

Three tabs:
  Analyze      - type a sentence (+ context), watch the 5 pipeline steps, answer the question
  Evaluation   - run all 4 systems on a dataset, see the metrics table and the cost-accuracy chart
  How it works - the method in one page, for judges
"""
import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ambires import Resolver  # noqa: E402
from ambires.clarify import LETTERS  # noqa: E402
from ambires.scorer import CueScorer  # noqa: E402

TYPE_COLORS = {"lexical": "#4C78A8", "structural": "#F58518", "semantic": "#54A24B",
               "referential": "#B279A2", "scope": "#E45756", "pragmatic": "#2A9D8F"}
ACTION_STYLE = {"PROCEED": ("#2E7D32", "No ambiguity found"),
                "RESOLVE": ("#1565C0", "Resolved from evidence"),
                "ASK": ("#E65100", "Needs clarification")}
EXAMPLES = {
    "Lexical: no context (asks)": ("I went to the bank.", ""),
    "Lexical: context -> money": ("I went to the bank.", "I needed to deposit my salary."),
    "Lexical: context -> river": ("I went to the bank.", "We wanted to go fishing on the river."),
    "Same sentence, context -> fee": ("Is there a charge?", "I want home delivery of the order."),
    "Same sentence, context -> battery": ("Is there a charge?", "My phone battery is almost dead."),
    "Structural: telescope": ("I saw the man with the telescope.", ""),
    "Structural: context resolves": ("I saw the man with the telescope.",
                                     "I was using my new telescope on the roof."),
    "Referential: he": ("John told Bill that he was late.", ""),
    "Scope: every ... a": ("Every student read a book.",
                           "The teacher assigned the same novel to the whole class."),
    "Semantic: married": ("Raj and Priya are married.", "Their wedding was last year."),
    "Pragmatic: next Friday": ("Let's meet next Friday.", ""),
    "No ambiguity": ("Please close the door.", ""),
    "Polysemous but clear": ("The bat flew out of the cave at night.", ""),
    "Known failure: PP prior": ("He hit the ball with the bat.", ""),
    "Known failure: idiom": ("All of a sudden it rained.", ""),
}

st.set_page_config(page_title="Ambiguity Resolver", page_icon="🔀", layout="wide")
st.markdown("""<style>
.chip{display:inline-block;padding:2px 9px;margin:2px;border-radius:12px;font-size:.82rem;
      background:rgba(120,120,120,.15)}
.step{border:1px solid rgba(120,120,120,.35);border-radius:10px;padding:8px 10px;min-height:86px}
.step b{font-size:.95rem}.step small{opacity:.75}
.sent{font-size:1.45rem;line-height:2.4rem}
.sent mark{border-radius:6px;padding:2px 4px;color:white}
.sent sup{font-size:.6rem;opacity:.9;margin-left:2px}
</style>""", unsafe_allow_html=True)

# ---------------- sidebar ----------------
st.sidebar.title("🔀 Ambiguity Resolver")
st.sidebar.caption("Detect → score with context → resolve or ask → update")
tau = st.sidebar.slider("Confidence threshold τ", 0.50, 0.95, 0.65, 0.05,
                        help="Resolve without asking only if the best reading has at least this probability.")
beta = st.sidebar.slider("Evidence weight β", 0.5, 4.0, 2.0, 0.5,
                         help="How much each clue word counts.")
st.sidebar.caption("Defaults were tuned on the dev set. Move τ to see the ask-vs-guess trade-off live.")
resolver = Resolver(CueScorer(beta), tau=tau)


def load_example():
    t, c = EXAMPLES[st.session_state.example]
    st.session_state.text, st.session_state.context = t, c
    st.session_state.analysis = resolver.analyze(t, c)


st.sidebar.selectbox("Demo sentences", list(EXAMPLES), key="example", on_change=load_example, index=None,
                     placeholder="Pick an example…")
if st.session_state.get("history"):
    st.sidebar.markdown("**Recent**")
    for h in st.session_state.history[-5:][::-1]:
        st.sidebar.caption(f"{h[2]} · {h[0]}")

tab_an, tab_ev, tab_how, tab_inv = st.tabs(["🔍 Analyze", "📊 Evaluation", "ℹ️ How it works",
                                            "📦 Smart inventory (integration)"])


def highlight(a):
    out, last = "", 0
    for amb in sorted(a.ambiguities, key=lambda x: x.start):
        if amb.start < last:            # overlapping triggers: skip the inner one
            continue
        out += html.escape(a.text[last:amb.start])
        col = TYPE_COLORS.get(amb.type, "#666")
        out += (f"<mark style='background:{col}'>{html.escape(a.text[amb.start:amb.end])}"
                f"<sup>{amb.type}</sup></mark>")
        last = amb.end
    return f"<div class='sent'>{out + html.escape(a.text[last:])}</div>"


def prob_chart(amb, chosen_id):
    df = pd.DataFrame({"reading": [i.label for i in amb.interpretations],
                       "probability": amb.probs,
                       "chosen": [i.id == chosen_id for i in amb.interpretations]})
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title=None),
        y=alt.Y("reading:N", sort="-x", title=None),
        color=alt.condition("datum.chosen", alt.value("#1565C0"), alt.value("#9E9E9E")),
        tooltip=["reading", alt.Tooltip("probability:Q", format=".2f")])
    text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("probability:Q", format=".2f"))
    rule = alt.Chart(pd.DataFrame({"tau": [tau]})).mark_rule(strokeDash=[4, 4], color="#E65100").encode(x="tau:Q")
    return (bars + text + rule).properties(height=42 * len(df) + 10)


# ---------------- Analyze tab ----------------
with tab_an:
    c1, c2 = st.columns([3, 2])
    text = c1.text_input("Sentence", key="text", placeholder="e.g. I went to the bank.")
    context = c2.text_input("Context (optional: the previous message)", key="context")
    if st.button("Analyze", type="primary", disabled=not text):
        a = resolver.analyze(text, context)
        st.session_state.analysis = a

    a = st.session_state.get("analysis")
    if a:
        # 1. pipeline stepper
        n = len(a.ambiguities)
        conf = min((x.confidence for x in a.ambiguities), default=None)
        col, label = ACTION_STYLE[a.action]
        steps = [("1 · Detect", f"{n} trigger(s)", ", ".join(x.type for x in a.ambiguities) or "none"),
                 ("2 · Score", f"lowest confidence {conf:.2f}" if conf is not None else "—", "softmax over clues"),
                 ("3 · Decide", a.action, f"τ = {tau:.2f}"),
                 ("4 · Clarify", "question shown" if a.action == "ASK" else "not needed", ""),
                 ("5 · Output", "waiting for answer" if a.action == "ASK" else "final reading ready", "")]
        for c, (title, main, sub) in zip(st.columns(5), steps):
            border = f"border-color:{col};border-width:2px" if title.startswith("3") else ""
            c.markdown(f"<div class='step' style='{border}'><b>{title}</b><br>{main}<br><small>{sub}</small></div>",
                       unsafe_allow_html=True)
        st.write("")

        # 2. sentence with highlighted triggers + decision badge
        st.markdown(highlight(a), unsafe_allow_html=True)
        st.markdown(f"<span style='background:{col};color:white;padding:4px 12px;border-radius:14px'>"
                    f"{a.action} · {label}</span>", unsafe_allow_html=True)
        if a.context:
            st.caption(f"Context used: “{a.context}”")
        st.write("")

        # 3. one card per ambiguity
        for k, amb in enumerate(a.ambiguities):
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                h1.markdown(f"**{amb.type.title()} ambiguity** on “{amb.trigger}”")
                h2.metric("confidence", f"{amb.confidence:.2f}", f"{amb.confidence - tau:+.2f} vs τ",
                          delta_color="normal")
                st.altair_chart(prob_chart(amb, a.chosen.get(k)), width="stretch")
                chips = "".join(f"<span class='chip'>{html.escape(i.label)}: "
                                f"{', '.join(ev) if ev else 'no clues'}</span>"
                                for i, ev in zip(amb.interpretations, amb.evidence))
                st.markdown("Evidence found → " + chips, unsafe_allow_html=True)

        # 4. clarification as a chat
        if a.action == "ASK":
            with st.chat_message("assistant", avatar="🔀"):
                st.write(a.question)
                k = min((j for j in range(len(a.ambiguities)) if j not in a.chosen),
                        key=lambda j: a.ambiguities[j].confidence)
                amb = a.ambiguities[k]
                order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
                for col_btn, (j, i) in zip(st.columns(len(order)), enumerate(order)):
                    if col_btn.button(f"({LETTERS[j]}) {amb.interpretations[i].label}", key=f"opt{j}"):
                        st.session_state.analysis = resolver.update(a, LETTERS[j])
                        st.rerun()
                reply = st.text_input("…or answer in your own words", key=f"free{len(a.explanation)}")
                if st.button("Send") and reply:
                    st.session_state.analysis = resolver.update(a, reply)
                    st.rerun()
        else:
            finals = [next(i.label for i in a.ambiguities[k].interpretations if i.id == v)
                      for k, v in a.chosen.items()]
            st.success("**Final interpretation:** " + ("; ".join(finals) if finals else
                                                       "literal reading (nothing ambiguous)"))
            hist = st.session_state.setdefault("history", [])
            entry = (a.text, a.context, a.action)
            if not hist or hist[-1] != entry:
                hist.append(entry)

        with st.expander("🔎 Why did the system decide this? (full trace)"):
            for line in a.explanation:
                st.code(line, language=None)
    else:
        st.info("Type a sentence and press **Analyze**, or pick a demo sentence in the sidebar.")

# ---------------- Evaluation tab ----------------
with tab_ev:
    from eval.run_eval import evaluate, expand, systems

    files = sorted(p.name for p in (ROOT / "data").glob("*.jsonl"))
    st.markdown("Runs **our system and three baselines** on a labelled dataset with a simulated user, "
                "using the τ and β from the sidebar.")
    e1, e2 = st.columns([2, 1])
    split = e1.selectbox("Dataset", files, index=files.index("test.jsonl") if "test.jsonl" in files else 0)
    if "test" not in split:
        e1.caption("⚠️ Dev data: for development only, not evidence.")
    if e2.button("Run evaluation", type="primary"):
        raw = (ROOT / "data" / split).read_text(encoding="utf-8-sig").splitlines()
        data = expand([json.loads(l) for l in raw if l.strip()])
        with st.spinner("Running 4 systems + τ sweep…"):
            summary, per_item = [], {}
            for name, sys_ in systems(tau, beta).items():
                r, rows = evaluate(name, sys_, data, tau, beta)
                summary.append(r); per_item[name] = rows
            sweep = []
            for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
                r, _ = evaluate("PROPOSED", Resolver(CueScorer(beta), tau=t), data, t, beta)
                sweep.append({"tau": t, "questions per item": r["questions_per_item"],
                              "accuracy": r["end_to_end_acc"]})
        st.session_state.eval = (split, summary, per_item, sweep, data)

    if st.session_state.get("eval"):
        split, summary, per_item, sweep, data = st.session_state.eval
        df = pd.DataFrame(summary).set_index("system")
        show = {"det_f1": "Detection F1", "unnecessary_clar_rate": "Unnecessary Qs ↓",
                "missed_clar_rate": "Missed Qs ↓", "context_resolution_acc": "Context-resolution acc",
                "end_to_end_acc": "Final accuracy", "questions_per_item": "Questions / item",
                "utility": "Utility (λ=0.25)", "utility_ci": "Utility 95% CI"}
        st.markdown(f"**{split}** · {summary[0]['n']} evaluated cases")
        st.dataframe(df[list(show)].rename(columns=show).style.format(
            {v: "{:.2f}" for k, v in show.items() if k != "utility_ci"}), width="stretch")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Accuracy vs. questions asked** (higher-left is better)")
            curve = pd.DataFrame(sweep)
            pts = pd.DataFrame([{"system": n, "questions per item": r["questions_per_item"],
                                 "accuracy": r["end_to_end_acc"]} for n, r in zip(df.index, summary)])
            b1, b2 = pts.set_index("system").loc["B1_never_ask"], pts.set_index("system").loc["B2_always_ask"]
            rnd = pd.DataFrame({"questions per item": [b1.iloc[0], b2.iloc[0]], "accuracy": [b1.iloc[1], b2.iloc[1]]})
            line = alt.Chart(curve).mark_line(point=True, color="#1565C0").encode(
                x="questions per item:Q", y=alt.Y("accuracy:Q", scale=alt.Scale(zero=False)),
                tooltip=["tau", alt.Tooltip("accuracy:Q", format=".2f"),
                         alt.Tooltip("questions per item:Q", format=".2f")])
            rand = alt.Chart(rnd).mark_line(strokeDash=[5, 5], color="#9E9E9E").encode(
                x="questions per item:Q", y="accuracy:Q")
            dots = alt.Chart(pts).mark_point(size=110, filled=True).encode(
                x="questions per item:Q", y="accuracy:Q", color="system:N", tooltip=["system"])
            st.altair_chart((rand + line + dots).properties(height=320), width="stretch")
            st.caption("Blue = our system at different τ. Dashed = asking at random. "
                       "Our curve should sit above the dashed line.")
        with g2:
            st.markdown("**Utility by system** (accuracy − 0.25 × questions)")
            ub = alt.Chart(df.reset_index()).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("utility:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("system:N", sort="-x"),
                color=alt.condition(alt.datum.system == "PROPOSED", alt.value("#1565C0"), alt.value("#9E9E9E")),
                tooltip=["system", alt.Tooltip("utility:Q", format=".3f"), "utility_ci"])
            st.altair_chart(ub.properties(height=320), width="stretch")

        st.markdown("**Failure cases of our system** (wrong final reading, or an unnecessary question)")
        errs = [{"id": it["id"], "text": it["text"], "context": it["context"], "gold": it["gold_label"],
                 "first action": r["first_action"], "final": r["final"], "expected": it["gold_interpretation"]}
                for it, r in zip(data, per_item["PROPOSED"])
                if not r["correct"] or (r["asked"] and it["gold_label"] != "ASK")]
        st.dataframe(pd.DataFrame(errs), width="stretch", hide_index=True)
    else:
        st.info("Pick a dataset and press **Run evaluation**.")

# ---------------- How it works tab ----------------
with tab_how:
    st.markdown("""
### The problem
Text is **ambiguous** when it has two or more distinct meanings and a reader can't tell which was meant.
Most systems **guess silently**. This one shows its uncertainty and **asks only when the evidence is not enough**.

### The pipeline
1. **Detect** – six detectors find *possible* ambiguity: lexical (bank), structural (with the telescope),
   referential (he), scope (every … a), semantic (are married), pragmatic (next Friday).
2. **Score** – each reading gets a probability from its prior and the clue words found in the sentence and context:
""")
    st.latex(r"s_i=\log(\text{prior}_i)+\beta\cdot\text{clues}_i\qquad p_i=\frac{e^{s_i}}{\sum_j e^{s_j}}")
    st.markdown("""
3. **Decide** – if the best probability ≥ τ → **RESOLVE**; if no trigger → **PROCEED**; otherwise → **ASK**.
4. **Clarify** – one multiple-choice question, most likely reading first.
5. **Update** – the answer (A/B/C or free text) fixes the reading.

### How we measure it
* **Detection** precision / recall / F1, including sentences with **no** ambiguity.
* **Resolution**: context-resolution accuracy, final accuracy, **questions per item**.
* **Clarification quality**: unnecessary-question rate and missed-question rate.
* Compared with **never-ask**, **always-ask** and **no-context** baselines, with 95% bootstrap CIs and McNemar tests.
""")


# ---------------- Smart inventory tab (integration) ----------------
with tab_inv:
    from app.inventory_tab import render as render_inventory  # noqa: E402
    render_inventory()
