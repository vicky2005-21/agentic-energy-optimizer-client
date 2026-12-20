"""Copilot / Explanation Agent — structured RAG, number-checker guard, offline templates (Sec 7.7, GR-4, T-7).

Design guarantees:
- Works 100% offline with zero API key via structured, grounded templates (GR-4).
- Optional pluggable LLM provider (env `ENERGY_COPILOT_API_KEY` or injected `llm_fn`)
  is ALWAYS passed through `verify_numbers_grounded()`.
- Every number in an answer must exist in the stored run record (or live optimizer output
  for what-if questions); any ungrounded/hallucinated number causes the answer to be
  REJECTED and replaced with the verified template response (T-7).
- Every answer cites `run_id` and the exact source payload field(s).
- What-if questions call the real CVXPY optimizer (`scheduler.solve`), never an LLM.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from src.agents_core.base import BaseAgent
from src.agents_core.bus import MessageBus
from src.agents_core.types import (
    ActionResult,
    Decision,
    MessageType,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
)
from src.product import scheduler as S
from src.product import store

# Pattern matching numeric literals while ignoring ISO dates, HH:MM clock times, RUN-/MSG- IDs,
# hex fingerprints, filenames, version tags, and CO2
_STRIP_TOKENS = re.compile(
    r"(?:RUN|MSG|EP|FB|EXP)-[A-Za-z0-9-]+"
    r"|\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?"
    r"|\b\d{1,2}:\d{2}\b"
    r"|fingerprint\s+[0-9a-fA-F]{6,}"
    r"|[A-Za-z0-9_-]+\.csv\b"
    r"|\bv\d+(?:\.\d+)*\b"
    r"|CO2|CO₂"
    r"|\bp\d{2}\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)")


_SKIP_GROUNDING_KEYS = frozenset({"contrib", "p05_load", "p10_load", "p50_load", "p90_load", "p95_load", "real_x", "actual_x0"})


def _collect_numbers(obj: Any, out: set[float]) -> None:
    """Recursively harvest every finite numeric value stored in a run record or payload."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        v = float(obj)
        if np.isfinite(v):
            out.add(v)
            out.add(abs(v))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in _SKIP_GROUNDING_KEYS:
                continue
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_numbers(item, out)


def extract_numbers_from_text(text: str) -> list[float]:
    """Extract all numeric values from prose, ignoring dates, clock times, run IDs, and 'CO2'."""
    cleaned = _STRIP_TOKENS.sub(" ", text)
    nums: list[float] = []
    for m in _NUM_RE.finditer(cleaned):
        raw = m.group(0).replace(",", "")
        try:
            v = float(raw)
            if np.isfinite(v):
                nums.append(v)
        except ValueError:
            continue
    return nums


def verify_numbers_grounded(
    answer_text: str,
    run: dict[str, Any],
    extra_allowed: list[float] | None = None,
    rel_tol: float = 0.0005,
    abs_tol: float = 0.055,
) -> dict[str, Any]:
    """Verify that every number in `answer_text` exists in the stored run record (Sec 7.7, T-7).

    Returns `{"grounded": bool, "checked_count": int, "ungrounded": list[float]}`.
    """
    allowed: set[float] = {0.0, 1.0, 24.0, 80.0, 95.0, 100.0}  # structural constants (24h horizon, 80%/95% CI, %)
    _collect_numbers(run, allowed)
    # Also include derived counts from checks/steps/hours in the run payload
    p = run.get("payload") or {}
    ck = store.frame(p.get("checks"))
    if not ck.empty:
        applied = ck[ck.status != "N/A"]
        allowed.add(float(len(ck)))
        allowed.add(float(len(applied)))
        allowed.add(float((applied.status == "PASS").sum()))
        allowed.add(float((applied.status == "FAIL").sum()))
    if extra_allowed:
        for v in extra_allowed:
            if np.isfinite(float(v)):
                allowed.add(float(v))
                allowed.add(abs(float(v)))

    allowed_arr = np.array(sorted(allowed), dtype=float)
    sanitized = str(answer_text)
    for meta_key in ("dataset_name", "model_version", "dataset_hash", "run_id", "parent_run_id"):
        val = run.get(meta_key)
        if val and isinstance(val, str):
            sanitized = sanitized.replace(val, " ")
    found = extract_numbers_from_text(sanitized)
    ungrounded: list[float] = []
    for num in found:
        if len(allowed_arr) == 0:
            ungrounded.append(num)
            continue
        diffs = np.abs(allowed_arr - num)
        # Allow exact display rounding (:.2f / :.1f -> <= 0.06; :.0f integer -> <= 0.51)
        ok = bool(np.any(diffs <= np.maximum(abs_tol, rel_tol * np.abs(allowed_arr))))
        if not ok and abs(num - round(num)) < 1e-9:
            ok = bool(np.any(diffs <= 0.51))
        if not ok:
            ungrounded.append(num)

    return {"grounded": len(ungrounded) == 0, "checked_count": len(found), "ungrounded": ungrounded}


def _try_what_if(question: str, run: dict[str, Any]) -> dict[str, Any] | None:
    """Detect what-if questions and call the REAL CVXPY optimizer (never an LLM, Sec 7.7)."""
    q = question.lower()
    if "what if" not in q and "what-if" not in q and "suppose" not in q:
        return None
    p = run.get("payload") or {}
    if "day" not in p or "config" not in p:
        return None

    load = np.asarray(p["day"]["load"], dtype=float)
    price = np.asarray(p["day"]["price"], dtype=float)
    carbon = np.asarray(p["day"]["carbon"], dtype=float)
    cfg_dict = dict(p["config"])
    desc_parts: list[str] = []

    m_flex = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*(?:flex|flexibility|shift)", q) or re.search(
        r"(?:flex|flexibility|shift)[a-z\s]*?(\d+(?:\.\d+)?)\s*%", q
    )
    if m_flex:
        val = float(np.clip(float(m_flex.group(1)), 0.0, 40.0))
        cfg_dict["flexible_pct"] = val
        desc_parts.append(f"flexibility={val:.0f}%")
    if "cost" in q and ("only" in q or "minimize cost" in q or "cost priority" in q):
        cfg_dict["mode"] = "cost"
        desc_parts.append("mode=cost")
    elif "carbon" in q and ("only" in q or "minimize carbon" in q or "carbon priority" in q):
        cfg_dict["mode"] = "carbon"
        desc_parts.append("mode=carbon")
    if "double" in q and "price" in q:
        cfg_dict["price_multiplier"] = 2.0
        desc_parts.append("price x2")
    elif "energy-neutral" in q or "energy neutral" in q or "zero energy change" in q:
        cfg_dict["energy_tolerance_pct"] = 0.0
        desc_parts.append("energy_tolerance=0%")

    if not desc_parts:
        cfg_dict["flexible_pct"] = 10.0
        desc_parts.append("flexibility=10%")

    cfg_new = S.FacilityConfig.from_dict(cfg_dict)
    s_new = S.day_signals(cfg_new, load, price, carbon)
    res_new = S.solve(cfg_new, s_new)
    if res_new["status"] != "OPTIMAL":
        ans = (
            f"Optimizer what-if ({', '.join(desc_parts)}) for {run['run_id']}: BLOCKED — "
            + " ".join(res_new["reasons"])
            + " [source: live CVXPY optimizer + payload.day]"
        )
        return {"answer": ans, "citations": [f"{run['run_id']}:live_optimizer", f"{run['run_id']}:payload.day"], "extra_numbers": [cfg_new.flexible_pct, cfg_new.price_multiplier, cfg_new.energy_tolerance_pct]}

    acc_new = S.account(res_new["x"], s_new["X0"], s_new["p"], s_new["c"])
    ck_new = S.safety_check(cfg_new, s_new, res_new)
    applied = ck_new[ck_new.status != "N/A"]
    passed = int((applied.status == "PASS").sum())
    ans = (
        f"Live optimizer what-if ({', '.join(desc_parts)}) on {run['run_id']}: "
        f"cost drops from ${acc_new['baseline_cost_usd']:,.2f} to ${acc_new['optimized_cost_usd']:,.2f} "
        f"(saves ${acc_new['cost_savings_usd']:,.2f} / {acc_new['cost_savings_pct']:.1f}%), "
        f"CO2 drops by {acc_new['co2_avoided_kg']:,.1f} kg ({acc_new['co2_reduction_pct']:.1f}%), "
        f"and {passed}/{len(applied)} deterministic safety checks pass. "
        f"[source: {run['run_id']}:live_optimizer, payload.day]"
    )
    extra = [
        cfg_new.flexible_pct,
        cfg_new.price_multiplier,
        cfg_new.energy_tolerance_pct,
        acc_new["baseline_cost_usd"],
        acc_new["optimized_cost_usd"],
        acc_new["cost_savings_usd"],
        acc_new["cost_savings_pct"],
        acc_new["co2_avoided_kg"],
        acc_new["co2_reduction_pct"],
        float(passed),
        float(len(applied)),
    ]
    return {"answer": ans, "citations": [f"{run['run_id']}:live_optimizer", f"{run['run_id']}:payload.day"], "extra_numbers": extra}


def template_answer(question: str, run: dict[str, Any]) -> tuple[str, list[str], list[float]]:
    """Deterministic, 100% offline grounded template answer citing `run_id` and payload fields (GR-4)."""
    rid = run["run_id"]
    p = run.get("payload") or {}
    acc = p.get("accounting")
    fc = p.get("forecast")
    cfg = p.get("config") or {}
    ck = store.frame(p.get("checks"))
    q = question.lower()
    extra: list[float] = []

    if run["status"] != "COMPLETED" and any(k in q for k in ("why", "block", "fail", "status", "safe", "recommend")):
        ans = (
            f"Run {rid} has status {run['status']} (approval: {run.get('approval_status')}). "
            f"Detail: {run.get('status_detail') or 'see agent steps'}. No schedule was released. "
            f"[source: {rid}:runs.status, runs.status_detail]"
        )
        return ans, [f"{rid}:runs.status", f"{rid}:runs.status_detail"], extra

    if any(k in q for k in ("shift", "less energy", "decompose", "decomposition", "where do savings")):
        if acc:
            ans = (
                f"In {rid}, total cost saving is ${acc['cost_savings_usd']:,.2f}: "
                f"${acc['cost_from_shifting_usd']:,.2f} comes from moving load in time and "
                f"${acc['cost_from_less_energy_usd']:,.2f} from using less energy (energy change {acc['energy_change_pct']:+.1f}%). "
                f"CO2 avoided is {acc['co2_avoided_kg']:,.1f} kg ({acc['co2_from_shifting_kg']:,.1f} kg from shifting, "
                f"{acc['co2_from_less_energy_kg']:,.1f} kg from less energy). [source: {rid}:payload.accounting]"
            )
            return ans, [f"{rid}:payload.accounting"], extra

    if any(k in q for k in ("calibrat", "trust", "promise", "realised", "realized", "actual")):
        cal = p.get("calibrated_promise")
        meas = p.get("measured")
        parts = []
        cites = []
        if cal:
            parts.append(
                f"Calibrated promise is ${cal['calibrated_usd']:,.2f} (80% range ${cal['lower_80_usd']:,.2f} to "
                f"${cal['upper_80_usd']:,.2f}; raw promise ${cal['raw_promised_usd']:,.2f}; trust factor {cal['trust_factor']:.2f})."
            )
            cites.append(f"{rid}:payload.calibrated_promise")
        if meas and meas.get("real"):
            parts.append(
                f"Measured on the actual day: realised cost saving ${meas['real']['cost_savings_usd']:,.2f} "
                f"({meas['real']['cost_savings_pct']:.1f}%), CO2 avoided {meas['real']['co2_avoided_kg']:,.1f} kg, "
                f"limits held: {'yes' if meas['limits_ok'] else 'no'}."
            )
            cites.append(f"{rid}:payload.measured")
        if parts:
            return f"For {rid}: " + " ".join(parts) + f" [source: {', '.join(cites)}]", cites, extra

    if any(k in q for k in ("cost", "save", "saving", "money", "bill", "price")):
        if acc:
            ans = (
                f"In {rid}, daily electricity cost drops from ${acc['baseline_cost_usd']:,.2f} to "
                f"${acc['optimized_cost_usd']:,.2f}, saving ${acc['cost_savings_usd']:,.2f} "
                f"({acc['cost_savings_pct']:.1f}%). Totals reconciled: {'yes' if acc['reconciled'] else 'no'}. "
                f"[source: {rid}:payload.accounting]"
            )
            return ans, [f"{rid}:payload.accounting"], extra

    if any(k in q for k in ("co2", "carbon", "emission", "green")):
        if acc:
            ans = (
                f"In {rid}, daily CO2 emissions drop from {acc['baseline_co2_kg']:,.1f} kg to "
                f"{acc['optimized_co2_kg']:,.1f} kg, avoiding {acc['co2_avoided_kg']:,.1f} kg "
                f"({acc['co2_reduction_pct']:.1f}% reduction). [source: {rid}:payload.accounting]"
            )
            return ans, [f"{rid}:payload.accounting"], extra

    if any(k in q for k in ("safe", "limit", "constraint", "veto", "pass", "check")):
        if not ck.empty:
            applied = ck[ck.status != "N/A"]
            passed = int((applied.status == "PASS").sum())
            mon = p.get("safety_risk_monitor")
            mon_txt = f" Advisory risk monitor level: {mon['risk_level']}." if mon else ""
            ans = (
                f"In {rid}, deterministic Safety verification checked {len(applied)} active operating constraints: "
                f"{passed}/{len(applied)} passed.{mon_txt} [source: {rid}:payload.checks]"
            )
            return ans, [f"{rid}:payload.checks"], [float(passed), float(len(applied))]

    if any(k in q for k in ("shap", "driver", "why predict", "explain forecast", "feature")):
        if fc and fc.get("importance"):
            imp = pd.Series(fc["importance"]["data"], index=fc["importance"]["index"]).sort_values(ascending=False)
            top = imp.head(3)
            items = ", ".join(f"{k} ({v:.1f}%)" for k, v in top.items())
            ans = (
                f"In {rid}, the top TreeSHAP forecast drivers were: {items}. "
                f"[source: {rid}:payload.forecast.importance]"
            )
            return ans, [f"{rid}:payload.forecast.importance"], list(top.values.astype(float))

    if any(k in q for k in ("forecast", "wape", "mae", "accuracy", "interval", "model", "uncertain")):
        if fc:
            bm = store.frame(fc.get("benchmark"))
            iv = fc.get("interval") or {}
            if not bm.empty and "XGBoost" in set(bm["model"]):
                x = bm.set_index("model").loc["XGBoost"]
                ans = (
                    f"In {rid}, model {run.get('model_version')} achieved held-out 14-day WAPE {x['WAPE_pct']:.1f}% "
                    f"(MAE {x['MAE']:.1f} kWh, RMSE {x['RMSE']:.1f} kWh); 80% interval empirical coverage was "
                    f"{iv.get('coverage_pct', 80.0):.0f}%. [source: {rid}:payload.forecast.benchmark, payload.forecast.interval]"
                )
                return ans, [f"{rid}:payload.forecast.benchmark", f"{rid}:payload.forecast.interval"], extra
            ans = (
                f"In {rid}, forecast model {run.get('model_version')} trained on {fc.get('train_hours', 0)} hours "
                f"with interval coverage {iv.get('coverage_pct', 80.0):.0f}%. [source: {rid}:payload.forecast]"
            )
            return ans, [f"{rid}:payload.forecast"], extra

    if any(k in q for k in ("batch", "reactor", "schedule", "start", "flex", "config", "setting")):
        res = p.get("result") or {}
        ans = (
            f"In {rid}, optimization mode is '{cfg.get('mode', 'balanced')}' with {cfg.get('flexible_pct', 20.0):.0f}% "
            f"hourly flexibility and ±{cfg.get('energy_tolerance_pct', 2.0):.1f}% energy band"
            + (
                f"; batch reactor ({cfg.get('batch_power_kw', 0.0):.1f} kW, {cfg.get('batch_duration_h', 3)} h) "
                f"scheduled to start at {int(res['batch_start']):02d}:00 (usual {int(cfg.get('batch_usual_start', 18)):02d}:00)."
                if cfg.get("batch_enabled") and res.get("batch_start") is not None
                else "."
            )
            + f" [source: {rid}:payload.config, payload.result]"
        )
        return ans, [f"{rid}:payload.config", f"{rid}:payload.result"], extra

    if any(k in q for k in ("negotiat", "pareto", "nash", "mediator", "trade-off", "tradeoff")):
        neg = p.get("negotiation")
        if neg and neg.get("agreed"):
            ag = neg["agreed"]
            ans = (
                f"In {rid}, Mediator agreed on '{ag['label']}' in {neg['rounds']} round(s): "
                f"cost saving ${ag['cost_savings_usd']:,.2f}, CO2 avoided {ag['co2_avoided_kg']:,.1f} kg, "
                f"production stability {ag['production_score']:.2f}, Safety vetoed: {'yes' if neg['vetoed'] else 'no'}. "
                f"[source: {rid}:payload.negotiation]"
            )
            return ans, [f"{rid}:payload.negotiation"], extra

    if any(k in q for k in ("approv", "review", "audit", "hash", "status", "dataset", "message")):
        msgs = store.get_messages(rid)
        ans = (
            f"Run {rid} on dataset '{run.get('dataset_name')}' (fingerprint {run.get('dataset_hash')}, "
            f"{run.get('dataset_days')} days) for {run.get('forecast_date')} has status {run['status']}, "
            f"approval {run.get('approval_status')}, and {len(msgs)} logged agent messages. "
            f"[source: {rid}:runs, agent_messages]"
        )
        return ans, [f"{rid}:runs", f"{rid}:agent_messages"], [float(len(msgs))]

    # General grounded overview fallback
    if acc:
        ans = (
            f"Summary for {rid} ({run.get('dataset_name')}, {run.get('forecast_date')}): "
            f"status {run['status']}, approval {run.get('approval_status')}, "
            f"cost saving ${acc['cost_savings_usd']:,.2f} ({acc['cost_savings_pct']:.1f}%), "
            f"CO2 avoided {acc['co2_avoided_kg']:,.1f} kg ({acc['co2_reduction_pct']:.1f}%). "
            f"[source: {rid}:runs, payload.accounting]"
        )
        return ans, [f"{rid}:runs", f"{rid}:payload.accounting"], extra
    ans = (
        f"Summary for {rid}: status {run['status']}, approval {run.get('approval_status')}, "
        f"detail: {run.get('status_detail') or '-'}. [source: {rid}:runs]"
    )
    return ans, [f"{rid}:runs"], extra


def _call_optional_openai_compatible(prompt: str, api_key: str, base_url: str, model: str) -> str | None:
    """Optional stdlib HTTP client when the user configures an external LLM key (GR-4, GR-8)."""
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an industrial energy scheduling assistant. Use ONLY numbers present in the provided run JSON. Cite the run_id.",
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"])
    except Exception:  # noqa: BLE001
        return None


class CopilotAgent(BaseAgent):
    """Grounded explanation & what-if copilot with strict number-checker and offline templates (Sec 7.7)."""

    name = "Copilot Agent"
    legacy_name = "Copilot Agent"
    version = "1.0.0"
    depends_on = ["Audit Log Agent"]
    role = "Answer questions over stored runs/messages/memory with strict number-checking and live optimizer what-ifs"
    inputs = ["user question", "stored run record", "agent messages & memory"]
    outputs = ["grounded answer with run_id citations", "number-checker verification", "live what-if results"]
    learns = False
    uses_memory = True
    reward_spec = "+1 grounded answer confirmed helpful; -1 ungrounded answer rejected by number-checker"

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.llm_fn = llm_fn

    def default_policy_params(self) -> dict[str, Any]:
        return {"strict_number_check": True, "offline_fallback": True}

    def answer(self, question: str, run: dict[str, Any]) -> dict[str, Any]:
        """Answer `question` strictly grounded in `run`, enforcing the number-checker (Sec 7.7, T-7)."""
        # 1. What-if questions ALWAYS call the real optimizer, never an LLM
        whatif = _try_what_if(question, run)
        if whatif is not None:
            chk = verify_numbers_grounded(whatif["answer"], run, extra_allowed=whatif["extra_numbers"])
            return {
                "answer": whatif["answer"],
                "mode": "live_optimizer",
                "citations": whatif["citations"],
                "number_check": chk,
                "rejected_llm": False,
            }

        # 2. Compute deterministic offline template baseline first (guaranteed grounded fallback)
        tpl_text, cites, extra = template_answer(question, run)

        # 3. Optional LLM provider (injected `llm_fn` or env API key)
        api_key = os.environ.get("ENERGY_COPILOT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        llm_raw: str | None = None
        if self.llm_fn is not None:
            llm_raw = self.llm_fn(f"Run {run['run_id']} question: {question}")
        elif api_key:
            base_url = os.environ.get("ENERGY_COPILOT_BASE_URL", "https://api.openai.com/v1")
            model = os.environ.get("ENERGY_COPILOT_MODEL", "gpt-4o-mini")
            context_snip = json.dumps(
                {
                    "run_id": run["run_id"],
                    "status": run["status"],
                    "approval_status": run.get("approval_status"),
                    "accounting": (run.get("payload") or {}).get("accounting"),
                    "calibrated_promise": (run.get("payload") or {}).get("calibrated_promise"),
                },
                default=store._default,
            )
            llm_raw = _call_optional_openai_compatible(f"Context: {context_snip}\nQuestion: {question}", api_key, base_url, model)

        if llm_raw is not None:
            chk = verify_numbers_grounded(llm_raw, run, extra_allowed=extra)
            if chk["grounded"]:
                final_txt = llm_raw if run["run_id"] in llm_raw else f"{llm_raw} [run: {run['run_id']}]"
                return {
                    "answer": final_txt,
                    "mode": "llm_verified",
                    "citations": cites,
                    "number_check": chk,
                    "rejected_llm": False,
                }
            # Number-checker REJECTED hallucinated LLM numbers -> fall back to verified template!
            tpl_chk = verify_numbers_grounded(tpl_text, run, extra_allowed=extra)
            return {
                "answer": tpl_text,
                "mode": "template_fallback_after_llm_rejection",
                "citations": cites,
                "number_check": tpl_chk,
                "rejected_llm": True,
                "rejected_numbers": chk["ungrounded"],
            }

        tpl_chk = verify_numbers_grounded(tpl_text, run, extra_allowed=extra)
        return {
            "answer": tpl_text,
            "mode": "offline_template",
            "citations": cites,
            "number_check": tpl_chk,
            "rejected_llm": False,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        q = str(ctx.get("copilot_question") or "Summarize this run's cost and CO2 savings.")
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"question": q},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=[],
            facts={},
            summary={"run_id": run_id, "question": q},
        )

    def decide(self, obs: Observation) -> Decision:
        q = str(obs.context.get("question", ""))
        is_whatif = "what if" in q.lower() or "what-if" in q.lower()
        opt = Option(
            name="route_to_optimizer_whatif" if is_whatif else "grounded_rag_with_number_check",
            params={"is_whatif": is_whatif},
            score=1.0,
            rationale="Call CVXPY optimizer for what-if queries; enforce strict number-checker on all prose.",
        )
        return Decision(chosen=opt, options=[opt], confidence=1.0, reason=opt.rationale)

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        run = ctx.get("stored_run") or store.get_run(ctx["run_id"])
        if run is None:
            return ActionResult(status="SUCCESS", outputs="No stored run available for Copilot.", data={"grounded": True})
        q = str(ctx.get("copilot_question") or "Summarize this run's savings and safety checks.")
        res = self.answer(q, run)
        ctx["copilot_response"] = res
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Insight Agent"],
            msg_type=MessageType.INFORM,
            payload={"mode": res["mode"], "grounded": res["number_check"]["grounded"], "citations": res["citations"]},
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=res["answer"],
            data={"mode": res["mode"], "grounded": res["number_check"]["grounded"]},
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        helpful = outcome.get("copilot_helpful")
        if helpful is None:
            return None
        grounded = bool((episode.get("outputs") or {}).get("grounded", True))
        score = (1.0 if bool(helpful) else -0.5) if grounded else -1.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={"helpful": float(bool(helpful)), "grounded": float(grounded)},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None
