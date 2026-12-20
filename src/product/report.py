"""Report agent: engineering report (PDF), hourly schedule (CSV) and full record (JSON).

Everything is rebuilt from the stored run, so every value in every export belongs to the
same run id, and the approval status is the current one at download time.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from src.product import store

LIMITATIONS = [
    "Operating limits are derived from the plant's load history unless entered by the user; they are not the "
    "equipment manufacturer's specification.",
    "Keeping daily energy within the band is a proxy for production; only the modelled batch process has an "
    "explicit completion requirement.",
    "Without a price or carbon column, German day-ahead prices and generation-mix carbon intensity are used; "
    "a site's actual tariff can differ.",
    "Savings are modelled for the forecast day and, where the real load is known, measured on that day. They "
    "are not realised financial savings of a factory.",
    "The system checks the configured operating limits; it does not certify process safety, and a person must "
    "approve every recommendation.",
]


def _hourly(run: dict) -> pd.DataFrame:
    p = run["payload"]
    h = store.frame(p.get("hourly"))
    if h.empty:
        return h
    fc = store.frame(p["forecast"]["forecast"])
    h.insert(0, "timestamp", pd.to_datetime(fc["timestamp"]).dt.strftime("%Y-%m-%d %H:%M"))
    h.insert(1, "forecast_kwh", fc["forecast_kwh"].values)
    h.insert(2, "forecast_lower_kwh", fc["lower_kwh"].values)
    h.insert(3, "forecast_upper_kwh", fc["upper_kwh"].values)
    h.insert(4, "actual_kwh", fc["actual_kwh"].values)
    h.insert(0, "run_id", run["run_id"])
    return h


def build_csv(run: dict) -> bytes:
    h = _hourly(run)
    if h.empty:
        return f"run_id,status\n{run['run_id']},{run['status']}\n".encode()
    return h.round(4).to_csv(index=False).encode()


def build_export_manifest(run: dict, candidate_id: str | None = None) -> dict:
    """Build a verifiable export manifest with watermark status and open warnings (B3).

    Marks any export as `DRAFT / NOT APPROVED` if the candidate is superseded, the run is on
    HOLD/BLOCKED/FAILED, any warning is unresolved, or approval_status != APPROVED.
    """
    p = run.get("payload") or {}
    cands = p.get("candidates") or []
    active_cid = p.get("active_candidate_id")
    target_cid = candidate_id or active_cid or ("P1" if cands else "standard")
    target_cand = next((c for c in cands if c.get("candidate_id") == target_cid), None)

    is_superseded = False
    if cands:
        if target_cid != active_cid:
            is_superseded = True
        elif target_cand is not None and target_cand.get("status") == "SUPERSEDED":
            is_superseded = True

    cand_fp = (
        target_cand.get("fingerprint")
        if target_cand is not None
        else (run.get("row_hash") or run.get("dataset_hash") or "")
    )

    rev_history = [
        {
            "candidate_id": c.get("candidate_id"),
            "parent_id": c.get("parent_id"),
            "status": c.get("status"),
            "fingerprint": c.get("fingerprint"),
            "restrictions": c.get("restrictions") or {},
            "energy_moved_kwh": c.get("energy_moved_kwh"),
            "cost_savings_usd": (c.get("accounting") or {}).get("cost_savings_usd"),
            "stress_pass_rate": (c.get("risk_verdict") or {}).get("pass_rate"),
        }
        for c in cands
    ]

    open_warnings: list[str] = []
    status = str(run.get("status") or "")
    approval = str(run.get("approval_status") or "NOT_RELEASED")
    if is_superseded:
        open_warnings.append(f"Candidate {target_cid} has been superseded by {active_cid}.")
    if status == "HOLD" or p.get("revision_outcome") == "HOLD":
        open_warnings.append(f"Run is on HOLD: {p.get('hold_reason') or run.get('status_detail') or 'unresolved risk'}.")
    elif status in ("BLOCKED", "FAILED"):
        open_warnings.append(f"Run status is {status}: {run.get('status_detail') or 'not completed'}.")
    if target_cand is not None:
        sv = target_cand.get("safety_verdict") or {}
        rv = target_cand.get("risk_verdict") or {}
        if sv and not sv.get("passed", True):
            open_warnings.append("Nominal deterministic Safety check failed.")
        if rv and not rv.get("passed", True):
            open_warnings.append(str(rv.get("summary") or "Stress-scenario criterion failed."))
    mon = p.get("safety_risk_monitor") or {}
    if mon.get("risk_level") == "HIGH":
        open_warnings.append(f"Advisory Safety Risk Monitor flagged HIGH real-day stress risk.")
    if approval != "APPROVED":
        open_warnings.append(f"Not approved by an engineer (current approval: {approval}).")

    is_current = (not is_superseded) and (status == "COMPLETED")
    is_draft = bool(is_superseded or status != "COMPLETED" or approval != "APPROVED" or len(open_warnings) > 0)
    watermark = "DRAFT / NOT APPROVED" if is_draft else "APPROVED FINAL"

    return {
        "run_id": run["run_id"],
        "candidate_id": target_cid,
        "candidate_fingerprint": cand_fp,
        "approval_status": approval,
        "run_status": status,
        "is_current": is_current,
        "is_superseded": is_superseded,
        "is_draft": is_draft,
        "watermark": watermark,
        "revision_history": rev_history,
        "open_warnings": open_warnings,
        "generated_utc": store.now(),
    }


def is_export_current(manifest: dict, latest_run: dict | None) -> bool:
    """Return True only if `manifest` still matches the active candidate & fingerprint of `latest_run` (B3)."""
    if latest_run is None or manifest.get("run_id") != latest_run.get("run_id"):
        return False
    if manifest.get("is_superseded") or latest_run.get("status") != "COMPLETED":
        return False
    p = latest_run.get("payload") or {}
    cands = p.get("candidates") or []
    if cands:
        active_cid = p.get("active_candidate_id")
        active = next((c for c in cands if c.get("candidate_id") == active_cid), None)
        if active is None:
            return False
        return (
            manifest.get("candidate_id") == active_cid
            and manifest.get("candidate_fingerprint") == active.get("fingerprint")
        )
    return True


def build_json(run: dict, steps=None, candidate_id: str | None = None) -> bytes:
    steps = steps if steps is not None else store.get_steps(run["run_id"]).to_dict("records")
    manifest = build_export_manifest(run, candidate_id=candidate_id)
    rec = {k: run.get(k) for k in ("run_id", "parent_run_id", "created_utc", "source", "dataset_name", "dataset_hash",
                                   "dataset_days", "forecast_date", "status", "status_detail", "model_version",
                                   "approval_status", "approval_note", "reviewer", "reviewed_utc")}
    p = run["payload"]
    rec.update(manifest=manifest,
               config=p.get("config"), signal_source=p.get("signal_source"), data_checks=p.get("data_report", {}).get("checks"),
               provenance=p.get("data_report", {}).get("provenance"), accounting=p.get("accounting"),
               result={k: v for k, v in (p.get("result") or {}).items() if k not in ("x", "y", "b")},
               forecast_benchmark=p.get("forecast", {}).get("benchmark"), forecast_day_metrics=p.get("forecast", {}).get("day_metrics"),
               interval=p.get("forecast", {}).get("interval"), constraint_checks=p.get("checks"),
               measured_on_real_day=p.get("measured", {}).get("real") if p.get("measured") else None,
               agent_steps=[{k: s.get(k) for k in ("agent", "status", "started_utc", "finished_utc", "seconds", "outputs", "error")}
                            for s in steps])
    return json.dumps(rec, indent=2, default=store._default).encode()


# --------------------------------------------------------------------------- #
def build_pdf(run: dict, store_steps=None) -> bytes:
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    p = run["payload"]
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, spaceAfter=4,
                        textColor=colors.HexColor("#13233a"))
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=10, spaceAfter=4,
                        textColor=colors.HexColor("#13233a"))
    B = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.5)
    SM = ParagraphStyle("sm", parent=B, fontSize=8, leading=10.5, textColor=colors.HexColor("#55657a"))
    INK, LINE, TINT = colors.HexColor("#13233a"), colors.HexColor("#c9d3df"), colors.HexColor("#eef2f7")

    def table(rows, widths, head=True):
        t = Table([[Paragraph(str(c), B) for c in r] for r in rows], colWidths=widths, repeatRows=1 if head else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if head:
            style += [("BACKGROUND", (0, 0), (-1, 0), TINT)]
        t.setStyle(TableStyle(style))
        return t

    W = 180 * mm
    manifest = build_export_manifest(run)
    el = [Paragraph("Energy Scheduling Assistant: engineering report", H1)]
    if manifest["is_draft"]:
        WARN_S = ParagraphStyle("warn", parent=B, fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#b91c1c"),
                                backColor=colors.HexColor("#fee2e2"), borderPadding=5, spaceAfter=6)
        el.append(Paragraph(
            f"<b>{manifest['watermark']}</b> — Candidate {manifest['candidate_id']} "
            f"(fp {str(manifest['candidate_fingerprint'])[:12]}) · Open warnings: {len(manifest['open_warnings'])}",
            WARN_S,
        ))
    el.extend([
          Paragraph(f"Run <b>{run['run_id']}</b> &nbsp;·&nbsp; candidate <b>{manifest['candidate_id']}</b> "
                    f"(fp {str(manifest['candidate_fingerprint'])[:12]}) &nbsp;·&nbsp; generated {manifest['generated_utc']}<br/>"
                    f"Status <b>{run['status']}</b> &nbsp;·&nbsp; approval <b>{run.get('approval_status') or '-'}</b>", B),
          Spacer(1, 6)])
    acc = p.get("accounting")
    cfg = p.get("config") or {}
    # summary
    if acc:
        el.append(table([["Daily cost", "Daily CO2", "Energy", "Constraints"],
                         [f"${acc['baseline_cost_usd']:,.2f} → ${acc['optimized_cost_usd']:,.2f} ({acc['cost_savings_pct']:.1f}% lower)",
                          f"{acc['baseline_co2_kg']:,.0f} → {acc['optimized_co2_kg']:,.0f} kg ({acc['co2_reduction_pct']:.1f}% lower)",
                          f"{acc['baseline_energy_kwh']:,.0f} → {acc['optimized_energy_kwh']:,.0f} kWh ({acc['energy_change_pct']:+.1f}%)",
                          _checks_summary(p)]], [W / 4] * 4))
    else:
        el.append(Paragraph(f"<b>No recommendation released.</b> {run.get('status_detail') or ''}", B))
    # 1 input dataset and assumptions
    el.append(Paragraph("1. Input dataset and operating assumptions", H2))
    el.append(Paragraph(f"Dataset <b>{run.get('dataset_name')}</b> (fingerprint {run.get('dataset_hash')}), "
                        f"{run.get('dataset_days')} days; forecast day <b>{run.get('forecast_date')}</b>"
                        f"{' (planned shutdown)' if p.get('shutdown') else ''}. Price and carbon intensity: {p.get('signal_source')}.", B))
    if cfg:
        a = cfg.get("mode")
        rows = [["Setting", "Value"],
                ["Objective", {"cost": "Minimize electricity cost", "carbon": "Minimize carbon emissions",
                               "balanced": "Balance cost and carbon (50/50)"}.get(a, f"Custom: cost weight {cfg.get('cost_weight', .5):.0%}")],
                ["Flexible share of non-batch load", f"{cfg['flexible_pct']:.0f}%"],
                ["Daily energy band", f"±{cfg['energy_tolerance_pct']:.1f}%" + (" (energy-neutral)" if cfg['energy_tolerance_pct'] == 0 else "")],
                ["Minimum / maximum load", f"{cfg['min_load_kwh']:,.1f} / {cfg['max_load_kwh']:,.1f} kWh"],
                ["Peak demand cap / ramp limit", f"{cfg['peak_cap_kwh']:,.1f} kWh / {cfg['ramp_kwh']:,.1f} kWh per hour"],
                ["Batch reactor", (f"{cfg['batch_power_kw']:,.1f} kW for {cfg['batch_duration_h']} h, usual start {cfg['batch_usual_start']:02d}:00, "
                                   f"window {cfg['batch_earliest_start']:02d}:00–{cfg['batch_latest_finish']:02d}:00, "
                                   f"{'movable' if cfg['batch_movable'] else 'fixed'}") if cfg["batch_enabled"] else "not modelled"],
                ["Equipment unavailable", ", ".join(f"{h:02d}:00" for h in cfg.get("unavailable_hours", [])) or "none"],
                ["What-if adjustments", f"price ×{cfg['price_multiplier']:.2f}, evening price ×{cfg['evening_price_multiplier']:.2f}, "
                                        f"night carbon ×{cfg['night_carbon_multiplier']:.2f}, forecast {cfg['forecast_perturbation_pct']:+.0f}%"]]
        el.append(table(rows, [60 * mm, 120 * mm]))
    # 2 data quality
    dr = p.get("data_report")
    if dr:
        el.append(Paragraph("2. Data quality assessment", H2))
        el.append(table([["Check", "Result", "Detail"]] + [[c["check"], c["status"], c["detail"]] for c in dr["checks"]],
                        [45 * mm, 18 * mm, 117 * mm]))
        el.append(Spacer(1, 4))
        el.append(table([["Data", "Type", "Source or method"]] + [[r["data"], r["type"], r["how"]] for r in dr["provenance"]],
                        [62 * mm, 20 * mm, 98 * mm]))
    # 3 forecasting
    fc = p.get("forecast")
    if fc:
        el.append(Paragraph("3. Forecasting methodology and accuracy", H2))
        el.append(Paragraph(
            "Day-ahead forecast: every load input is at least 24 hours old; calendar and production-calendar inputs are "
            f"known a day ahead. Benchmark on the 14 whole days before the forecast day ({fc['holdout'][0][:10]} to "
            f"{fc['holdout'][1][:10]}); models trained only on earlier data (chronological). Final XGBoost model retrained on "
            f"{fc['train_hours']:,} hours. 80% interval from held-out errors.", B))
        bm = store.frame(fc["benchmark"])
        el.append(table([["Model", "MAE kWh", "RMSE kWh", "MAPE %", "WAPE %", "R²", "Peak error %"]] +
                        [[r.model, f"{r.MAE:.1f}", f"{r.RMSE:.1f}", f"{r.MAPE_pct:.1f}", f"{r.WAPE_pct:.1f}", f"{r.R2:.3f}",
                          f"{r.peak_error_pct:.1f}"] for r in bm.itertuples()],
                        [44 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 31 * mm]))
        el.append(Paragraph(("XGBoost beats" if fc["beats_baseline"] else "XGBoost does NOT beat") +
                            f" the best simple rule ({fc['best_simple']}) on WAPE.", SM))
    # 4 load profiles
    h = store.frame(p.get("hourly"))
    if not h.empty:
        el.append(Paragraph("4. Original and optimized load profiles", H2))
        d = Drawing(W, 70 * mm)
        lp = LinePlot()
        lp.x, lp.y, lp.width, lp.height = 30, 25, W - 50, 70 * mm - 45
        hrs = list(range(24))
        series = [list(zip(hrs, h["baseline_kwh"].round(2))), list(zip(hrs, h["optimized_kwh"].round(2)))]
        fcv = store.frame(fc["forecast"])
        if fc["actual_known"]:
            series.append(list(zip(hrs, fcv["actual_kwh"].round(2))))
        lp.data = series
        cols = [colors.HexColor("#9aa6b5"), colors.HexColor("#1f4e9c"), colors.HexColor("#b5701a")]
        for i in range(len(series)):
            lp.lines[i].strokeColor = cols[i]
            lp.lines[i].strokeWidth = 1.8
        lp.xValueAxis.valueMin, lp.xValueAxis.valueMax, lp.xValueAxis.valueStep = 0, 23, 2
        lp.yValueAxis.valueMin = 0
        d.add(lp)
        lg = Legend()
        lg.x, lg.y, lg.fontSize = 40, 70 * mm - 8, 7.5
        lg.colorNamePairs = list(zip(cols, ["Original (forecast) load", "Optimized schedule", "Actual load (measured)"][:len(series)]))
        lg.columnMaximum, lg.alignment = 1, "right"
        d.add(lg)
        d.add(String(W / 2, 4, "Hour of day · kWh per hour", fontSize=7.5, textAnchor="middle"))
        el.append(d)
    # 5 optimization parameters and math
    res = p.get("result") or {}
    if res:
        el.append(Paragraph("5. Optimization", H2))
        el.append(Paragraph(
            "min J = α·(Σ p<sub>t</sub>x<sub>t</sub>)/P<sub>ref</sub> + β·(Σ c<sub>t</sub>x<sub>t</sub>)/C<sub>ref</sub>, with "
            "P<sub>ref</sub> = ΣX0·mean|p| and C<sub>ref</sub> = Σ c<sub>t</sub>X0<sub>t</sub> (positive references, valid for zero or "
            "negative prices). Subject to minimum and maximum load, peak cap, ramp, hourly flexibility, daily energy band, "
            "batch completion and equipment availability.", B))
        if res.get("status") == "OPTIMAL":
            el.append(Paragraph(f"Solved by {res['solver']} in {res['solve_ms']:.0f} ms"
                                + (f"; batch reactor starts at {res['batch_start']:02d}:00." if res.get('batch_start') is not None and cfg.get('batch_enabled') else "."), B))
        else:
            el.append(Paragraph("<b>Blocked:</b> " + " ".join(res.get("reasons") or []), B))
    # 6 cost and carbon
    if acc:
        el.append(Paragraph("6. Cost and carbon calculations", H2))
        el.append(Paragraph("Cost C = Σ<sub>t=1..24</sub> L<sub>t</sub>·P<sub>t</sub> (kWh × USD/kWh); emissions "
                            "E = Σ<sub>t=1..24</sub> L<sub>t</sub>·I<sub>t</sub> / 1000 (kWh × g/kWh → kg). Computed twice "
                            f"(vector and hour by hour): {'reconciled' if acc['reconciled'] else 'NOT reconciled'}.", B))
        el.append(table([["", "Cost (USD)", "CO2 (kg)"],
                         ["Original schedule", f"{acc['baseline_cost_usd']:,.2f}", f"{acc['baseline_co2_kg']:,.1f}"],
                         ["Optimized schedule", f"{acc['optimized_cost_usd']:,.2f}", f"{acc['optimized_co2_kg']:,.1f}"],
                         ["Saving", f"{acc['cost_savings_usd']:,.2f}", f"{acc['co2_avoided_kg']:,.1f}"],
                         ["  from moving load in time", f"{acc['cost_from_shifting_usd']:,.2f}", f"{acc['co2_from_shifting_kg']:,.1f}"],
                         ["  from using less energy", f"{acc['cost_from_less_energy_usd']:,.2f}", f"{acc['co2_from_less_energy_kg']:,.1f}"]],
                        [80 * mm, 50 * mm, 50 * mm]))
        m = p.get("measured")
        if m:
            el.append(Paragraph(
                f"Measured on the real day (plan followed with the minimal on-the-day correction): saving "
                f"${m['real']['cost_savings_usd']:,.2f} ({m['real']['cost_savings_pct']:.1f}%), "
                f"{m['real']['co2_avoided_kg']:,.1f} kg CO2; ideal with a perfect forecast ${m['ideal']['cost_savings_usd']:,.2f}; "
                f"all limits held on the real load: {'yes' if m['limits_ok'] else 'no'}.", B))
    # 7 constraints
    ck = store.frame(p.get("checks"))
    if not ck.empty:
        el.append(Paragraph("7. Constraint validation", H2))
        rows = [["Constraint", "Rule", "Limit", "Observed", "Result"]]
        for r in ck.to_dict("records"):
            fmt = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.2f}"  # noqa: E731
            rows.append([r["constraint"].replace("_", " "), r.get("rule") or r.get("detail", ""), fmt(r.get("limit")),
                         fmt(r.get("observed")), r["status"]])
        el.append(table(rows, [36 * mm, 70 * mm, 24 * mm, 24 * mm, 26 * mm]))
    # 8 approval
    el.append(Paragraph("8. Human approval status", H2))
    el.append(Paragraph(f"Status: <b>{run.get('approval_status')}</b>"
                        + (f" by {run.get('reviewer') or 'reviewer'} at {run.get('reviewed_utc')}" if run.get("reviewed_utc") else "")
                        + (f". Note: {run.get('approval_note')}" if run.get("approval_note") else "."), B))
    # 9 limitations and identification
    el.append(Paragraph("9. Limitations and run identification", H2))
    for lim in LIMITATIONS:
        el.append(Paragraph("• " + lim, B))
    el.append(Spacer(1, 4))
    el.append(Paragraph(f"Run {run['run_id']} · dataset fingerprint {run.get('dataset_hash')} · model {run.get('model_version')} · "
                        f"parent run {run.get('parent_run_id') or 'none'} · source {run.get('source')}.", SM))

    buf = io.BytesIO()

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#55657a"))
        canvas.drawString(15 * mm, 10 * mm, f"Energy Scheduling Assistant · {run['run_id']}")
        canvas.drawRightString(195 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                      title=f"Engineering report {run['run_id']}").build(el, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def _checks_summary(p) -> str:
    ck = store.frame(p.get("checks"))
    if ck.empty:
        return "-"
    applied = ck[ck.status != "N/A"]
    return f"{(applied.status == 'PASS').sum()}/{len(applied)} passed"


def build_executive_pdf(run: dict) -> bytes:
    """Concise 1-page executive summary PDF built strictly from the stored run (Sec 6.9)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    p = run["payload"]
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("eh1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, spaceAfter=4,
                        textColor=colors.HexColor("#13233a"))
    H2 = ParagraphStyle("eh2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, spaceBefore=8, spaceAfter=4,
                        textColor=colors.HexColor("#13233a"))
    B = ParagraphStyle("eb", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=13)
    LINE, TINT = colors.HexColor("#c9d3df"), colors.HexColor("#eef2f7")
    W = 180 * mm
    manifest = build_export_manifest(run)
    el = [Paragraph("Energy Scheduling Assistant — Executive Summary (1-Page Brief)", H1)]
    if manifest["is_draft"]:
        WARN_S = ParagraphStyle("ewarn", parent=B, fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#b91c1c"),
                                backColor=colors.HexColor("#fee2e2"), borderPadding=5, spaceAfter=6)
        el.append(Paragraph(
            f"<b>{manifest['watermark']}</b> — Candidate {manifest['candidate_id']} "
            f"(fp {str(manifest['candidate_fingerprint'])[:12]}) · Open warnings: {len(manifest['open_warnings'])}",
            WARN_S,
        ))
    el.extend([
        Paragraph(
            f"Run <b>{run['run_id']}</b> &nbsp;·&nbsp; Candidate <b>{manifest['candidate_id']}</b> &nbsp;·&nbsp; "
            f"Facility <b>{run.get('dataset_name')}</b> &nbsp;·&nbsp; Forecast day <b>{run.get('forecast_date')}</b> &nbsp;·&nbsp; "
            f"Status <b>{run['status']}</b> &nbsp;·&nbsp; Approval <b>{run.get('approval_status') or '-'}</b>",
            B,
        ),
        Spacer(1, 6),
    ])
    acc = p.get("accounting")
    cal = p.get("calibrated_promise")
    if acc:
        rows = [
            ["Key Metric", "Result (Stored Run)"],
            ["Electricity cost", f"${acc['baseline_cost_usd']:,.2f} -> ${acc['optimized_cost_usd']:,.2f} (saves ${acc['cost_savings_usd']:,.2f} / {acc['cost_savings_pct']:.1f}%)"],
            ["CO2 emissions", f"{acc['baseline_co2_kg']:,.0f} -> {acc['optimized_co2_kg']:,.0f} kg (avoids {acc['co2_avoided_kg']:,.1f} kg / {acc['co2_reduction_pct']:.1f}%)"],
            ["Saving breakdown", f"Load shifting: ${acc['cost_from_shifting_usd']:,.2f} | Energy reduction: ${acc['cost_from_less_energy_usd']:,.2f}"],
            ["Operating limits", _checks_summary(p)],
        ]
        if cal:
            rows.append(
                [
                    "Calibrated promise",
                    f"${cal['calibrated_usd']:,.2f} (80% range ${cal['lower_80_usd']:,.2f} to ${cal['upper_80_usd']:,.2f}; trust {cal['trust_factor']:.2f})",
                ]
            )
        t = Table([[Paragraph(str(c), B) for c in r] for r in rows], colWidths=[48 * mm, 132 * mm])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (-1, 0), TINT),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        el.append(t)
    else:
        el.append(Paragraph(f"<b>No schedule released.</b> {run.get('status_detail') or ''}", B))

    neg = p.get("negotiation")
    if neg and neg.get("agreed"):
        ag = neg["agreed"]
        el.append(Paragraph("Multi-Agent Negotiation Compromise", H2))
        el.append(
            Paragraph(
                f"Agreed Pareto compromise: <b>{ag['label']}</b> in {neg['rounds']} round(s) "
                f"(Nash score {ag['nash_score']:.3f}, production stability {ag['production_score']:.2f}, "
                f"Safety verdict: {'VETOED' if neg.get('vetoed') else 'ACCEPT'}).",
                B,
            )
        )

    el.append(Paragraph("Governance & Human Sign-Off", H2))
    el.append(
        Paragraph(
            f"Approval status: <b>{run.get('approval_status')}</b>"
            + (f" by {run.get('reviewer')} at {run.get('reviewed_utc')}" if run.get("reviewed_utc") else " (awaiting operator review).")
            + f" Dataset fingerprint: {run.get('dataset_hash')}. All figures are taken verbatim from stored run {run['run_id']}.",
            B,
        )
    )
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                      title=f"Executive Summary {run['run_id']}").build(el)
    return buf.getvalue()


def build_audit_pack(run: dict, steps=None, candidate_id: str | None = None) -> bytes:
    """Tamper-evident audit pack JSON including export manifest, SHA-256 hash chain, episodes, messages, and policies (Sec 6.9, B3)."""
    base_rec = json.loads(build_json(run, steps, candidate_id=candidate_id))
    manifest = base_rec["manifest"]
    rid = run["run_id"]
    chain = store.verify_audit_chain()
    eps = store.get_episodes(run_id=rid)
    msgs = store.get_messages(run_id=rid)
    fb = store.get_feedback(run_id=rid)
    pack = {
        "report_variant": "audit_pack",
        "run_id": rid,
        "manifest": manifest,
        "hash_chain": {
            "prev_hash": run.get("prev_hash"),
            "row_hash": run.get("row_hash"),
            "chain_verification": chain,
        },
        "record": base_rec,
        "agent_episodes": eps.to_dict("records") if not eps.empty else [],
        "agent_messages": msgs.to_dict("records") if not msgs.empty else [],
        "feedback": fb.to_dict("records") if not fb.empty else [],
    }
    return json.dumps(pack, indent=2, default=store._default).encode()
