"""Streamlit UI.  Run:  streamlit run app.py"""

import streamlit as st

from policypilot.pipeline import PolicyPilot

st.set_page_config(page_title="PolicyPilot", page_icon="⚖️", layout="wide")
st.title("⚖️ PolicyPilot")
st.caption("EU AI Act · GDPR · NIST AI RMF compliance research assistant — research support, not legal advice.")


@st.cache_resource(show_spinner="Indexing legal texts…")
def load() -> PolicyPilot:
    return PolicyPilot()


pilot = load()
ask_tab, triage_tab = st.tabs(["Ask a compliance question", "Risk-tier triage"])

with ask_tab:
    examples = [
        "What must we do before selling a CV-screening model in the EU?",
        "Is emotion recognition at work allowed under the EU AI Act?",
        "When does GDPR give people the right not to be subject to automated decisions?",
    ]
    q = st.selectbox("Try an example or type your own:", [""] + examples)
    q = st.text_input("Question", value=q)
    corrective = st.toggle("Corrective retrieval (re-search when evidence is weak)", value=True)
    if st.button("Ask", type="primary") and q:
        with st.spinner("Retrieving and reasoning…"):
            res = pilot.ask(q, corrective=corrective)
        st.markdown(res.answer.text)
        if res.answer.citations:
            st.subheader("Citations")
            for c in res.answer.citations:
                st.markdown(f"**{c.source_title}** — “{c.quote.strip()[:400]}”")
        with st.expander("How this answer was built"):
            for line in res.trace:
                st.write("•", line)

with triage_tab:
    uc = st.text_area(
        "Describe your AI system",
        "A startup sells a model that ranks job applicants' CVs and auto-rejects the bottom 30% for EU employers.",
    )
    if st.button("Classify risk tier") and uc:
        with st.spinner("Checking the AI Act…"):
            ra = pilot.triage(uc)
        if ra is None:
            st.warning("The model declined this request.")
        else:
            st.metric("Risk tier", ra.tier)
            st.write(ra.reasoning)
            st.markdown("**Key articles:** " + ", ".join(ra.key_articles))
            st.markdown("**Obligations**\n" + "\n".join(f"- {o}" for o in ra.obligations))
            if ra.questions_to_clarify:
                st.markdown("**Questions that could change the tier**\n" + "\n".join(f"- {q}" for q in ra.questions_to_clarify))
