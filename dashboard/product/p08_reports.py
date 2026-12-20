import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from dashboard import product_ui as U
from src.product import report as R
from src.product import store

U.page("08", "Reports and documentation", "Reports and documentation",
       "Download the engineering results of any run, and read how the system works, where the data comes from and "
       "what its limitations are.")

st.subheader("Download engineering results")
run = U.pick_run("rep_run")
rid = run["run_id"]
manifest = R.build_export_manifest(run)

# Export manifest & DRAFT / NOT APPROVED banner (B3)
if manifest["is_draft"]:
    warn_lines = "".join(f"<li>{html.escape(w)}</li>" for w in manifest["open_warnings"])
    st.markdown(
        f'<div class="warnbox"><b>{html.escape(manifest["watermark"])}</b> · '
        f'Candidate <code>{html.escape(str(manifest["candidate_id"]))}</code> '
        f'(fp <code>{html.escape(str(manifest["candidate_fingerprint"])[:12])}</code>) · '
        f'Exports will carry the <b>DRAFT / NOT APPROVED</b> banner.<ul>{warn_lines}</ul></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="okbox"><b>{html.escape(manifest["watermark"])}</b> · '
        f'Current active candidate <code>{html.escape(str(manifest["candidate_id"]))}</code> '
        f'(fp <code>{html.escape(str(manifest["candidate_fingerprint"])[:12])}</code>) · '
        f'Approved by {html.escape(str(run.get("reviewer") or "reviewer"))}.</div>',
        unsafe_allow_html=True,
    )

with st.expander("Export manifest (run ID, candidate, fingerprint, revision history, warnings)", expanded=False):
    st.json(manifest)

prefix = "DRAFT_" if manifest["is_draft"] else ""
a, b, c = st.columns(3)
with a:
    st.markdown('<div class="card"><div class="ph">PDF</div><p>Management review: inputs and assumptions, data quality, forecast accuracy, '
                'load profiles, optimization, cost and carbon, constraint validation, approval status, limitations.</p></div>',
                unsafe_allow_html=True)
    st.download_button(f"Download {'DRAFT ' if manifest['is_draft'] else ''}PDF report", R.build_pdf(run),
                       f"{prefix}{rid}_{manifest['candidate_id']}_engineering_report.pdf", "application/pdf",
                       width="stretch", type="primary")
with b:
    st.markdown('<div class="card"><div class="ph">CSV</div><p>Hourly schedules: forecast with interval, actual load, original and optimized '
                'load, batch reactor, price, carbon intensity, hourly cost and CO2.</p></div>', unsafe_allow_html=True)
    st.download_button(f"Download {'DRAFT ' if manifest['is_draft'] else ''}hourly CSV", R.build_csv(run),
                       f"{prefix}{rid}_{manifest['candidate_id']}_hourly_schedule.csv", "text/csv", width="stretch")
with c:
    st.markdown('<div class="card"><div class="ph">JSON</div><p>Reproducibility: manifest, configuration, data checks, provenance, model benchmark, '
                'results, constraint checks, approval and every agent step with timestamps.</p></div>', unsafe_allow_html=True)
    st.download_button(f"Download {'DRAFT ' if manifest['is_draft'] else ''}JSON record", R.build_json(run),
                       f"{prefix}{rid}_{manifest['candidate_id']}_record.json", "application/json", width="stretch")
st.caption(f"All exports are rebuilt from stored run {rid} (active candidate {manifest['candidate_id']} only; superseded candidates are never offered as current).")

st.subheader("Role-specific report variants (Report Agent 6.9)")
v1, v2 = st.columns(2)
with v1:
    st.markdown(
        '<div class="card"><div class="ph">Executive summary (1-page PDF)</div>'
        "<p>Concise management brief: headline cost/CO₂ savings, calibrated promise range, negotiation compromise, "
        "deterministic safety verdict, and approval sign-off.</p></div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download 1-page executive PDF",
        R.build_executive_pdf(run),
        f"{rid}_executive_summary.pdf",
        "application/pdf",
        width="stretch",
    )
with v2:
    st.markdown(
        '<div class="card"><div class="ph">Audit pack (JSON + SHA-256 hash chain)</div>'
        "<p>Complete governance bundle: stored run record, SHA-256 hash-chain proof and verification verdict, "
        "agent episodes, inter-agent messages, and human feedback history.</p></div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download audit pack JSON",
        R.build_audit_pack(run),
        f"{rid}_audit_pack.json",
        "application/json",
        width="stretch",
    )

st.subheader("Project documentation")
st.markdown('<p class="muted">The research study behind the product: results over 71 unseen test days, methods, data sources, '
            'and limitations.</p>', unsafe_allow_html=True)
docs = [
    ("views/9_How_It_Works.py", "How it works", "The problem, the nine agents and one recommendation, step by step"),
    ("views/17_Follow_One_Day.py", "Follow one day through the system", "Raw readings to approved plan, with the real numbers"),
    ("views/16_Whats_Different.py", "What is different", "Comparison with existing approaches"),
    ("views/10_Data_Sources.py", "Data: sources and processing", "Steel plant, German prices and carbon, derived limits"),
    ("views/11_Methods_and_Logic.py", "Methods and logic", "Features, forecasting protocol, the linear program, attribution"),
    ("views/3_Forecasting_Results.py", "Study: forecasting results", "Accuracy measures explained, error analysis"),
    ("views/14_Predict_and_Measure.py", "Study: predict, then measure", "Plans made on the forecast, measured on the real day"),
    ("views/8_Final_Summary.py", "Study: final summary", "All results against the proposal targets"),
    ("views/12_Tools_and_Code.py", "Tools and code", "What was used and what was built"),
    ("views/13_Limitations.py", "Limitations and next steps", "What the results do and do not show"),
    ("views/18_Glossary_and_Questions.py", "Glossary and common questions", "Every term, and answers to typical questions"),
]
cols = st.columns(2)
for i, (path, label, sub) in enumerate(docs):
    with cols[i % 2]:
        st.page_link(path, label=label, icon=":material/description:")
        st.caption(sub)
