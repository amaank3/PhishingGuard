from html import escape
from pathlib import Path
from textwrap import dedent
import sys

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phishguard.explore import (
    OUTCOMES, RISK_BANDS, outcome_summary, risk_summary, score_dataset, training_files, training_info,
)
from phishguard.artifacts import load_local_model
from phishguard.inference import assess_email, combine_email
from phishguard.text import MAX_EMAIL_CHARACTERS


TABLE_ROWS = 500
EMAIL_CHARACTERS = 10000
TRUE_LABELS = {0: "Legitimate", 1: "Spam or phishing"}
RATE_OF = {"TP": "of spam", "FN": "of spam", "FP": "of legitimate", "TN": "of legitimate"}
SCOPES = {
    "Held-out test emails": "Test",
    "Training emails": "Train",
    "No known training match": "Unknown",
    "All emails": None,
}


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
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified_ns):
    # Only load trusted local artifacts: joblib deserialization can execute code.
    return load_local_model(path)


@st.cache_resource(show_spinner=False, max_entries=3)
def load_scored(data_path, data_modified_ns, path, modified_ns):
    return score_dataset(load_model(path, modified_ns), data_path, training_info(path))


def section(title, subtitle):
    return f"""
<div class="pg-section">
    <div class="pg-section-title">{title}</div>
    <div class="pg-section-sub">{subtitle}</div>
</div>
"""


def percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def result_card(result, heading="Analysis result", facts=""):
    calibration_note = ("Sigmoid calibration fitted on separate internal data; reliability on unfamiliar email is not guaranteed."
                        if result.get("calibrated") else "Risk bands are provisional; the model score is not calibrated.")
    risk = result["risk"]
    probability = result["probability"]
    indicator_markup = "".join(f'<span class="pg-chip">{escape(term)}</span>' for term in result["indicators"])
    term_markup = "".join(f'<span class="pg-chip">{escape(term)}</span>' for term in result["top_phishing_terms"])
    if not indicator_markup:
        indicator_markup = '<span class="pg-muted">No predefined text signals detected.</span>'
    if not term_markup:
        term_markup = '<span class="pg-muted">Feature contributions unavailable for this model, or no positive terms identified.</span>'
    if facts:
        facts = f'<div class="pg-facts">{facts}</div>'

    return dedent(f"""
    <section class="pg-result">
        <div class="pg-result-header">
            <div>
                <div class="pg-result-label">{heading}</div>
                <div class="pg-decision">{escape('Suspicious' if result['classification'] == 'Phishing' else result['classification'])}</div>
            </div>
            <span class="pg-risk pg-{risk.lower()}">{risk} risk</span>
        </div>{facts}
        <div class="pg-score">
            <span class="pg-number">{probability * 100:.1f}%</span>
            <span class="pg-number-label">model risk score</span>
        </div>
        <div class="pg-track"><div class="pg-bar" style="width: {probability * 100:.1f}%"></div></div>
        <div class="pg-note">{calibration_note}</div>
        <div class="pg-group-title">Text indicators (handcrafted rules)</div>
        <div>{indicator_markup}</div>
        <div class="pg-group-title">Base-model features pushing toward suspicious</div>
        <div>{term_markup}</div>
    </section>
    """)


def outcome_tiles(summary):
    tiles = []
    for code, name in OUTCOMES.items():
        kind = "right" if code in ("TP", "TN") else "wrong"
        tiles.append(
            f'<div class="pg-stat">'
            f'<div class="pg-stat-name"><span class="pg-code pg-{kind}">{code}</span>{name}</div>'
            f'<div class="pg-stat-count">{summary["counts"][code]:,}</div>'
            f'<div class="pg-stat-rate">{percent(summary["rates"][code])} {RATE_OF[code]}</div>'
            f'</div>'
        )
    return f'<div class="pg-stats">{"".join(tiles)}</div>'


def clear_email_inputs():
    st.session_state["email_subject"] = ""
    st.session_state["email_body"] = ""


def analyze_email(model):
    st.markdown(section("Analyze an email", "Add a subject and message below to get started."), unsafe_allow_html=True)

    with st.form("email_analysis", clear_on_submit=False):
        subject = st.text_input("Email subject", key="email_subject", max_chars=1000, placeholder="e.g. Urgent: account verification required")
        body = st.text_area("Email body", key="email_body", max_chars=MAX_EMAIL_CHARACTERS - 1012, height=220, placeholder="Paste the email message here...")
        analyze_column, clear_column = st.columns([3, 1])
        with analyze_column:
            submitted = st.form_submit_button("Analyze email  →", use_container_width=True, type="primary")
        with clear_column:
            st.form_submit_button("Clear", on_click=clear_email_inputs, use_container_width=True)

    if submitted:
        message = combine_email(subject, body)
        if not message:
            st.warning("Enter a subject or email body to continue.")
        else:
            try:
                st.markdown(result_card(assess_email(model, message)), unsafe_allow_html=True)
            except ValueError as error:
                st.warning(str(error))


def explore_dataset(model, model_path):
    st.markdown(
        section("Explore a dataset", "Run the model over a downloaded dataset and see how every email was classified."),
        unsafe_allow_html=True,
    )

    # Each downloaded dataset has its own folder under data/; CSVs placed straight in data/ are listed too.
    data = ROOT / "data"
    files = sorted([*data.glob("*.csv"), *data.glob("*/*.csv")])
    if not files:
        st.info("No datasets found in the data folder. Download them from the project folder first.")
        st.code("uv run phishguard-download", language="bash")
        return

    info = training_info(model_path)
    trained_on = training_files(info)

    def describe(path):
        name = path.relative_to(data).as_posix()
        return f"{name}  (the model was trained on this file)" if path.resolve() in trained_on else name

    chosen = st.selectbox("Dataset", files, index=None, format_func=describe, placeholder="Choose a dataset to score")
    if chosen is None:
        return
    chosen_name = chosen.relative_to(data).as_posix()

    with st.spinner(f"Scoring every email in {chosen_name}..."):
        try:
            scored = load_scored(str(chosen), chosen.stat().st_mtime_ns, str(model_path), model_path.stat().st_mtime_ns)
        except ValueError as error:
            st.error(f"Could not read {chosen_name}: {error}")
            return

    used_for = set(scored["split"])
    if used_for == {"Unknown"}:
        scope = "All emails"
        if not trained_on:
            st.caption("This model has no training record, so the app cannot tell which emails it learned from. Retrain it to separate held-out test emails from training emails.")
        else:
            names = ", ".join(path.name for path in trained_on)
            st.caption(
                f"The app could not match these emails to the ones the model was trained on ({names}), so it cannot "
                "tell which of them the model saw during training. If this file shares emails with the training "
                "data, the results below will look better than they would on new mail."
            )
    else:
        options = [name for name, code in SCOPES.items() if code is None or code in used_for]
        # Open on the held-out emails of a training file, and on the unmatched emails of any other file.
        first = "Held-out test emails" if chosen.resolve() in trained_on else "No known training match"
        scope = st.radio("Emails to include", options, index=options.index(first) if first in options else 0, horizontal=True)
        if SCOPES[scope]:
            scored = scored[scored["split"] == SCOPES[scope]]
        note = "Held-out emails were excluded from fitting; related templates may still make the evaluation optimistic. Training emails are the ones the model learned from."
        if "Unknown" in used_for:
            note += " Current models match normalized content; an unmatched message is not proof of independence."
        st.caption(note)

    if scope in ("All emails", "Training emails"):
        st.warning("These results may include training examples and are descriptive, not independent test performance.")
    summary = outcome_summary(scored)
    st.download_button("Export evaluation summary", pd.Series(summary).to_json(indent=2),
                       file_name="evaluation_summary.json", mime="application/json")
    st.markdown(outcome_tiles(summary), unsafe_allow_html=True)
    st.markdown(
        f'<div class="pg-note">{len(scored):,} emails &nbsp;•&nbsp; Accuracy {percent(summary["accuracy"])} &nbsp;•&nbsp; '
        f'Precision {percent(summary["precision"])} &nbsp;•&nbsp; Recall {percent(summary["recall"])} &nbsp;•&nbsp; '
        f'F1 {percent(summary["f1"])}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="pg-group-title">Risk bands</div>', unsafe_allow_html=True)
    st.dataframe(
        risk_summary(scored),
        hide_index=True,
        column_config={"Spam share": st.column_config.NumberColumn(format="%.1f%%")},
    )

    st.markdown('<div class="pg-group-title">Emails</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    outcome = left.selectbox(
        "Outcome", [None, *OUTCOMES],
        format_func=lambda code: "All outcomes" if code is None else f"{code} · {OUTCOMES[code]}",
    )
    risk = right.selectbox(
        "Risk band", [None, *RISK_BANDS],
        format_func=lambda band: "All risk bands" if band is None else band,
    )

    matches = scored
    if outcome:
        matches = matches[matches["outcome"] == outcome]
    if risk:
        matches = matches[matches["risk"] == risk]
    if matches.empty:
        st.info("No emails match these filters.")
        return

    shown = matches.sort_values("probability", ascending=False).head(TABLE_ROWS)
    table = pd.DataFrame({
        "Outcome": shown["outcome"],
        "Verdict": shown["classification"],
        "Risk": shown["risk"],
        "Score": shown["probability"] * 100,
        "True label": shown["label"].map(TRUE_LABELS),
        "Used for": shown["split"],
        "Email": shown["text"].str.slice(0, 160).str.replace(r"\s+", " ", regex=True),
    })
    if (shown["split"] == "Unknown").all():
        table = table.drop(columns="Used for")

    selection = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        # A new key per filter combination clears the selected row when the list changes.
        key=f"emails|{chosen_name}|{scope}|{outcome}|{risk}",
        column_config={"Score": st.column_config.NumberColumn(format="%.1f%%")},
    )
    if len(matches) > len(shown):
        st.caption(f"Showing the {len(shown):,} highest-scoring of {len(matches):,} matching emails. Select a row to read the email.")
    else:
        st.caption(f"{len(matches):,} matching emails, highest score first. Select a row to read the email.")

    rows = selection.selection.rows
    if not rows:
        return

    email = shown.iloc[rows[0]]
    facts = f'True label: <b>{TRUE_LABELS[email["label"]]}</b> &nbsp;•&nbsp; Outcome: <b>{email["outcome"]}</b> ({OUTCOMES[email["outcome"]]})'
    if email["split"] != "Unknown":
        facts += f' &nbsp;•&nbsp; {"Held-out test email" if email["split"] == "Test" else "Training email"}'
    st.markdown(result_card(assess_email(model, email["text"]), "Selected email", facts), unsafe_allow_html=True)

    text = email["text"]
    # st.html plus escape() shows the email as inert text: st.markdown would turn
    # anything link-shaped inside a phishing email into a live link.
    st.html(f'<pre class="pg-email">{escape(text[:EMAIL_CHARACTERS])}</pre>')
    if len(text) > EMAIL_CHARACTERS:
        st.caption(f"Showing the first {EMAIL_CHARACTERS:,} of {len(text):,} characters.")


model_path = ROOT / "models" / "selected.joblib"
if not model_path.is_file():
    model_path = ROOT / "models" / "baseline.joblib"
if not model_path.is_file():
    st.error("No trained model found. Run the training command from the project folder first.")
    st.code("uv run phishguard-train", language="bash")
    st.stop()

try:
    model = load_model(str(model_path), model_path.stat().st_mtime_ns)
except (ValueError, OSError, ImportError):
    st.error("The local model could not be loaded. Retrain it with the current environment.")
    st.stop()
st.caption("Research classifier: positive training labels include phishing, fraud and spam. Predictions can be wrong; a Low score does not establish that an email is safe.")

analyze_tab, explore_tab = st.tabs(["Analyze an email", "Explore a dataset"])
with analyze_tab:
    analyze_email(model)
with explore_tab:
    explore_dataset(model, model_path)

st.markdown(
    '<div class="pg-footer">Text classification &nbsp; • &nbsp; Local inference &nbsp; • &nbsp; CS 410<br>'
    'Datasets are downloaded from Kaggle and keep their own licenses; see the README</div>',
    unsafe_allow_html=True,
)
