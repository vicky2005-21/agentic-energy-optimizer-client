"""Client document: project specification, measured resource use and hosting requirements.

    python scripts/generate_spec_pdf.py   ->  report/Project_Specification_and_Hosting_Requirements.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "Project_Specification_and_Hosting_Requirements.pdf"

INK, MUTED, LINE, TINT, ACCENT = (colors.HexColor(c) for c in ("#13233a", "#55657a", "#c9d3df", "#eef2f7", "#0f766e"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=INK, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.5, textColor=MUTED, spaceAfter=10)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, textColor=INK, spaceBefore=12, spaceAfter=5)
B = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2, textColor=INK)
SM = ParagraphStyle("sm", parent=B, fontSize=8.3, leading=11, textColor=MUTED)
W = 180 * mm


def table(rows, widths, head=True, bold_last=False, zebra=True):
    data = [[Paragraph(str(c), B) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), TINT)]
    if bold_last:
        st += [("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e7f5f2"))]
    t.setStyle(TableStyle(st))
    return t


def bullets(items):
    return [Paragraph("• " + i, B) for i in items]


el = [
    Paragraph("Energy Scheduling Assistant", H1),
    Paragraph("Project specification, measured resource requirements and production hosting plan · Version 1.0 · November 2026", SUB),

    Paragraph("1. Product summary", H2),
    Paragraph("An AI-powered industrial energy decision-support application. A user uploads a facility's electricity-use "
              "history (or selects a sample industrial dataset); nine coordinated software agents validate the data, "
              "forecast the next 24 hours, compute a cost- and carbon-aware operating schedule within every operating limit, "
              "verify it independently, and release it for human approval with a full audit trail and downloadable "
              "engineering reports. The system recommends only; it never controls equipment.", B),
    Spacer(1, 5),
    table([["Component", "Specification"],
           ["Application", "Web application (Python / Streamlit), 8 product pages + project documentation"],
           ["Agents", "Data, Feature, Forecasting, Optimization, Carbon accounting, Constraint safety, Audit log, Dashboard, Report, "
                      "run by a central orchestrator with dependency handling"],
           ["AI forecasting", "XGBoost day-ahead model, benchmarked against persistence, linear regression and random forest; "
                              "TreeSHAP explanations; 80% prediction intervals"],
           ["Optimization", "Linear / mixed-integer program (CVXPY with Clarabel and HiGHS): cost, carbon or balanced objective; "
                            "9 constraint families incl. batch process and equipment availability"],
           ["Data storage", "SQLite database for run history, approvals and stored datasets (PostgreSQL-ready)"],
           ["Outputs", "Engineering report (PDF), hourly schedule (CSV), full reproducibility record (JSON) for every run"],
           ["Quality", "30 automated tests, including release acceptance tests (invalid data, infeasible limits, failure handling)"]],
          [38 * mm, 142 * mm]),

    Paragraph("2. Measured resource use", H2),
    Paragraph("Measured on the delivered application (Python 3.13) with real industrial datasets of up to one year of hourly data.", B),
    Spacer(1, 4),
    table([["Measurement", "Value", "Meaning"],
           ["Web server memory, running", "≈ 510 MB", "Python runtime, AI and optimization libraries loaded, page caches"],
           ["Additional memory per analysis run", "≈ 100–150 MB", "Training five forecasting models and solving the schedule"],
           ["Peak memory of one analysis (fresh process)", "≈ 350 MB", "Libraries plus one full nine-agent run"],
           ["CPU work per analysis run", "≈ 4.5 CPU-seconds", "≈ 1 second wall time when 4+ cores are available; slower on 1 shared core"],
           ["Optimization solve time", "3.5–13 ms", "Linear program / mixed-integer program for one day"],
           ["Stored data per run", "≈ 0.3 MB", "Configuration, forecast, schedule, checks, approval, agent log"],
           ["Application files (deployable build)", "≈ 12 MB", "Code, models, documentation data and sample datasets"],
           ["Python environment", "≈ 0.6 GB", "Installed packages on the server"]],
          [62 * mm, 32 * mm, 86 * mm]),
    Spacer(1, 3),
    Paragraph("With several users at the same time, memory and CPU add up: three simultaneous analyses need roughly "
              "510 + 3 × 150 ≈ 960 MB and about 13 CPU-seconds of work.", SM),

    Paragraph("3. Why a free hosting plan is not sufficient", H2),
    *bullets([
        "<b>Memory:</b> free web plans provide 512 MB RAM. The application alone uses about 510 MB, so any analysis run pushes "
        "it over the limit and the server is restarted (out-of-memory), interrupting the user.",
        "<b>No persistent storage:</b> free plans have no permanent disk. The run history, approvals and audit records are "
        "deleted on every restart or redeployment, which defeats the audit and approval requirements.",
        "<b>Sleeping service:</b> free services stop after about 15 minutes without visitors; the next visitor waits around a "
        "minute for a cold start, which is not acceptable for an operational tool or a client demonstration.",
        "<b>Shared, limited CPU:</b> model training is CPU-intensive; on a fraction of a shared core each analysis takes many "
        "times longer.",
        "<b>No backups, no service guarantee:</b> nothing protects the decision history if the instance is lost.",
    ]),

    Paragraph("4. Hardware requirements", H2),
    table([["", "Minimum (1–2 users)", "Recommended (production, up to ~10 users)"],
           ["Memory (RAM)", "1 GB", "2 GB dedicated"],
           ["CPU", "1 vCPU", "1–2 dedicated vCPU"],
           ["Persistent storage", "5 GB SSD", "10 GB SSD (≈ 30,000 stored runs) + daily backups"],
           ["Network", "HTTPS, 1 Mbps per user", "HTTPS with custom domain, SSL certificate"],
           ["Availability", "Best effort", "Always on (no sleep), automatic restart, health checks"]],
          [38 * mm, 58 * mm, 84 * mm]),

    Paragraph("5. Software requirements", H2),
    table([["Layer", "Requirement"],
           ["Operating system", "Linux (Ubuntu 22.04+ / Debian 12) or container platform; Docker image provided"],
           ["Runtime", "Python 3.13"],
           ["Libraries", "pandas 3.0, NumPy 2.5, scikit-learn 1.9, XGBoost 3.4, CVXPY 1.9 (Clarabel, HiGHS), Streamlit 1.65, "
                         "Plotly 7.1, ReportLab 5.0 (pinned in deploy/requirements.txt)"],
           ["Database", "SQLite on persistent disk (path set by ENERGY_APP_DB); PostgreSQL optional for multi-server setups"],
           ["User side", "Any modern browser (Chrome, Edge, Firefox, Safari); no installation"],
           ["External data", "German day-ahead prices and carbon data bundled; optional refresh from the public Energy-Charts API"]],
          [38 * mm, 142 * mm]),

    KeepTogether([
        Paragraph("6. Recommended production hosting plan and monthly cost", H2),
        Paragraph("Managed cloud hosting (for example Render Standard instance; an equivalent 2 GB virtual server from "
                  "another provider gives a similar cost).", B),
        Spacer(1, 4),
        table([["Item", "Purpose", "Monthly (Rs.)"],
               ["Web service: 2 GB RAM, 1 dedicated CPU, always on (USD 25)", "Runs the application and the nine agents", "2,175"],
               ["Persistent SSD disk, 10 GB (USD 2.50)", "Run history, approvals, audit records survive restarts", "218"],
               ["Off-site daily backup storage", "Protects the decision history", "150"],
               ["Custom domain and SSL certificate (≈ Rs. 1,200 per year)", "Professional, secure address", "100"],
               ["GST 18% on cloud services", "Indian tax on the cloud items above", "458"],
               ["Monitoring, security updates and maintenance", "Uptime alerts, dependency and OS patches, health checks", "599"],
               ["<b>Total per month</b>", "", "<b>Rs. 3,700</b>"]],
              [86 * mm, 66 * mm, 28 * mm], bold_last=True),
        Spacer(1, 3),
        Paragraph("USD prices converted at Rs. 87 per US dollar. Cloud prices are indicative list prices at the time of writing "
                  "and should be confirmed at purchase; exchange-rate changes can move the total slightly.", SM),
    ]),

    Paragraph("7. Performance after deployment", H2),
    table([["Metric", "Expected on the recommended plan"],
           ["Full nine-agent analysis (one year of hourly data)", "about 2–5 seconds on 1 dedicated CPU"],
           ["Schedule re-solve in the Optimization studio", "under 0.1 second"],
           ["Page load", "under 2 seconds after the first visit"],
           ["Concurrent users", "up to about 10 viewing; 3 analyses running at the same time without memory pressure"],
           ["Data retention", "all runs, approvals and audit records kept, with daily backups"]],
          [80 * mm, 100 * mm]),

    Paragraph("8. Security and operations", H2),
    *bullets([
        "HTTPS only; no passwords or payment data stored by the application.",
        "Uploaded files are processed in memory; only the validated hourly data and run results are stored.",
        "Every recommendation is logged with run id, timestamps, dataset fingerprint (SHA-256), model version and approval decision.",
        "Health check endpoint for automatic restart; daily backup of the database.",
        "Scaling path: larger instance (4 GB / 2 CPU) or PostgreSQL if usage grows beyond about 10 concurrent users.",
    ]),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(15 * mm, 10 * mm, "Energy Scheduling Assistant · Project specification and hosting requirements")
    canvas.drawRightString(195 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


OUT.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=17 * mm,
                  title="Energy Scheduling Assistant: specification and hosting requirements").build(el, onFirstPage=footer,
                                                                                                    onLaterPages=footer)
print("wrote", OUT)
