from html import escape
from pathlib import Path
from textwrap import dedent
import sys

import joblib
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phishguard.inference import assess_email, combine_email


st.set_page_config(
    page_title="PhishingGuard | Email Analyzer",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

css = (ROOT / "assets" / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

st.markdown("""
<section class="pg-hero">
    <div class="pg-eyebrow">🛡 &nbsp; PHISHINGGUARD &nbsp; / &nbsp; CS 410</div>
    <div class="pg-title">Know before<br>you click.</div>
    <p class="pg-description">Paste an email to check for phishing patterns, see a risk estimate, and understand which signals influenced the result.</p>
</section>
<div class="pg-section">
    <div class="pg-section-title">Analyze an email</div>
    <div class="pg-section-sub">Add a subject and message below to get started.</div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified_ns):
    return joblib.load(path)


model_path = ROOT / "models" / "baseline.joblib"
if not model_path.is_file():
    st.error("No trained model found. Run the training command from the project folder first.")
    st.code("python -m phishguard.train --data data/phishing_email.csv data/llm_external.csv", language="bash")
    st.stop()

model = load_model(str(model_path), model_path.stat().st_mtime_ns)

with st.form("email_analysis", clear_on_submit=False):
    subject = st.text_input("Email subject", placeholder="e.g. Urgent: account verification required")
    body = st.text_area("Email body", height=220, placeholder="Paste the email message here...")
    submitted = st.form_submit_button("Analyze email  →", use_container_width=True, type="primary")

if submitted:
    message = combine_email(subject, body)
    if not message:
        st.warning("Enter a subject or email body to continue.")
    else:
        result = assess_email(model, message)
        risk = result["risk"]
        probability = result["probability"]
        indicators = result["indicators"]
        terms = result["top_phishing_terms"]

        indicator_markup = "".join(f'<span class="pg-chip">{escape(term)}</span>' for term in indicators)
        term_markup = "".join(f'<span class="pg-chip">{escape(term)}</span>' for term in terms)
        if not indicator_markup:
            indicator_markup = '<span class="pg-muted">No predefined text signals detected.</span>'
        if not term_markup:
            term_markup = '<span class="pg-muted">No strong positive terms identified.</span>'

        st.markdown(dedent(f"""
        <section class="pg-result">
            <div class="pg-result-header">
                <div>
                    <div class="pg-result-label">Analysis result</div>
                    <div class="pg-decision">{escape(result['classification'])}</div>
                </div>
                <span class="pg-risk pg-{risk.lower()}">{risk} risk</span>
            </div>
            <div class="pg-score">
                <span class="pg-number">{probability * 100:.1f}%</span>
                <span class="pg-number-label">estimated phishing probability</span>
            </div>
            <div class="pg-track"><div class="pg-bar" style="width: {probability * 100:.1f}%"></div></div>
            <div class="pg-note">Risk bands are provisional; the model score is not calibrated.</div>
            <div class="pg-group-title">Detected indicators</div>
            <div>{indicator_markup}</div>
            <div class="pg-group-title">Influential terms</div>
            <div>{term_markup}</div>
        </section>
        """), unsafe_allow_html=True)

st.markdown('<div class="pg-footer">TF-IDF &nbsp; • &nbsp; Logistic regression &nbsp; • &nbsp; CS 410</div>', unsafe_allow_html=True)
