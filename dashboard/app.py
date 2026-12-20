"""Entry point:  streamlit run dashboard/app.py

Energy Scheduling Assistant: eight product pages for the operational workflow
(input -> nine agents -> recommendation -> approval -> report), followed by the project
documentation (the research study's results and explanations).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Energy Scheduling Assistant", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

product = [
    st.Page("product/p01_overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("product/p02_new_analysis.py", url_path="new-analysis", title="New analysis", icon=":material/upload_file:"),
    st.Page("product/p03_agent_execution.py", url_path="agent-execution", title="Agent execution", icon=":material/account_tree:"),
    st.Page("product/p04_forecasting.py", url_path="ai-forecasting", title="AI forecasting", icon=":material/insights:"),
    st.Page("product/p05_optimization.py", url_path="optimization-studio", title="Optimization studio", icon=":material/tune:"),
    st.Page("product/p06_safety.py", url_path="safety-validation", title="Safety and validation", icon=":material/verified_user:"),
    st.Page("product/p07_recommendations.py", url_path="recommendations", title="Recommendations", icon=":material/fact_check:"),
    st.Page("product/p08_reports.py", url_path="reports", title="Reports and documentation", icon=":material/description:"),
    st.Page("product/p09_learning_lab.py", url_path="learning-lab", title="Learning lab (simulator)", icon=":material/science:"),
    st.Page("product/p10_negotiation.py", url_path="negotiation", title="Negotiation & trade-offs", icon=":material/handshake:"),
    st.Page("product/p11_risk_uncertainty.py", url_path="risk-uncertainty", title="Risk & uncertainty", icon=":material/shield:"),
    st.Page("product/p12_agent_brain.py", url_path="agent-brain", title="Agent brain", icon=":material/psychology:"),
    st.Page("product/p13_agent_communication.py", url_path="agent-communication", title="Agent communication", icon=":material/forum:"),
    st.Page("product/p14_system_health.py", url_path="system-health", title="System health", icon=":material/monitor_heart:"),
    st.Page("product/p16_how_agents_think.py", url_path="how-agents-think", title="For the professor: how agents think", icon=":material/school:"),
    st.Page("product/p15_contributions.py", url_path="contributions", title="Our contributions (C1–C5)", icon=":material/workspace_premium:"),
]
study = [
    st.Page("views/1_Project_Overview.py", title="Study overview"),
    st.Page("views/2_Dataset_Overview.py", title="Dataset overview"),
    st.Page("views/3_Forecasting_Results.py", title="Forecasting results"),
    st.Page("views/4_Optimization_Recommendation.py", title="Optimization (study)"),
    st.Page("views/14_Predict_and_Measure.py", title="Predict tomorrow, then measure"),
    st.Page("views/5_Carbon_Accounting.py", title="Carbon accounting"),
    st.Page("views/6_Constraint_Safety.py", title="Constraint safety"),
    st.Page("views/7_Audit_Log.py", title="Audit log (study)"),
    st.Page("views/8_Final_Summary.py", title="Final summary"),
    st.Page("views/15_Try_Your_Data.py", title="Sample plants and CSV templates"),
]
docs = [
    st.Page("views/9_How_It_Works.py", title="How it works"),
    st.Page("views/17_Follow_One_Day.py", title="Follow one day through the system"),
    st.Page("views/16_Whats_Different.py", title="What is different"),
    st.Page("views/10_Data_Sources.py", title="Data: sources and processing"),
    st.Page("views/11_Methods_and_Logic.py", title="Methods and logic"),
    st.Page("views/12_Tools_and_Code.py", title="Tools and code"),
    st.Page("views/13_Limitations.py", title="Limitations and next steps"),
    st.Page("views/18_Glossary_and_Questions.py", title="Glossary and common questions"),
]

with st.sidebar:
    st.markdown('<div style="font-size:1.12rem;font-weight:700;color:#fff;margin:.2rem 0 .1rem 0">⚡ Energy Scheduling Assistant</div>'
                '<div style="font-size:.78rem;color:#aebbd0;margin-bottom:.9rem">AI decision support for industrial energy: '
                'forecast, schedule, validate, approve</div>', unsafe_allow_html=True)

st.navigation({"Energy Scheduling Assistant": product, "Documentation · study results (71 test days)": study,
               "Documentation · how it works": docs}, expanded=True).run()
