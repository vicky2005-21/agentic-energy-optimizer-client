"""Adaptive multi-agent orchestrator with bounded re-planning rounds (AG-3.1..AG-3.3)."""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from typing import Any

from src.agents_core.base import BaseAgent
from src.agents_core.bus import InMemoryMessageBus, MessageBus
from src.agents_core.registry import AgentRegistry
from src.agents_core.types import Episode, Message, MessageType, utc_now

OK_STATUSES = {"SUCCESS", "REUSED"}


class InjectedFailure(RuntimeError):
    """Raised on purpose to demonstrate dependency handling."""


class AdaptiveOrchestrator:
    """Runs registered `BaseAgent` instances with dependency guards, messaging, and bounded loops.

    Preserves all legacy statuses (`PENDING`, `RUNNING`, `SUCCESS`, `REUSED`, `BLOCKED`,
    `FAILED`, `SKIPPED`) and live UI callbacks while adding:
    - typed pub/sub messaging via `MessageBus` (`AG-2`),
    - episode recording per executed agent (`AG-1.1`),
    - conditional bounded re-planning rounds (`max_rounds=3`, `AG-3.1`, `AG-3.2`).
    """

    def __init__(
        self,
        registry: AgentRegistry,
        bus: MessageBus | None = None,
        on_update: Callable[[list[dict[str, Any]]], None] | None = None,
        max_rounds: int = 3,
        enable_extended_agents: bool = False,
        core_legacy_names: list[str] | None = None,
        append_round_steps: bool = False,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self.registry = registry
        self.bus: MessageBus = bus or InMemoryMessageBus(persist=True)
        self.on_update = on_update or (lambda steps: None)
        self.max_rounds = int(max_rounds)
        self.enable_extended_agents = bool(enable_extended_agents)
        self.core_legacy_names = set(core_legacy_names) if core_legacy_names is not None else None
        self.append_round_steps = bool(append_round_steps)

        self.ctx: dict[str, Any] = {}
        self.episodes: list[Episode] = []
        self.rounds_executed: int = 1
        self.steps: list[dict[str, Any]] = [
            {
                "agent": a.legacy_name or a.name,
                "canonical_agent": a.name,
                "depends_on": list(a.depends_on),
                "purpose": a.role,
                "status": "PENDING",
                "inputs": "",
                "outputs": "",
                "error": "",
                "started_utc": None,
                "finished_utc": None,
                "seconds": None,
                "round": 1,
            }
            for a in self._visible_agents()
        ]

    def _visible_agents(self) -> list[BaseAgent]:
        if self.enable_extended_agents or self.core_legacy_names is None:
            return self.registry.all()
        return [a for a in self.registry.all() if (a.legacy_name or a.name) in self.core_legacy_names]

    def _step(self, agent: BaseAgent, round_num: int = 1) -> dict[str, Any] | None:
        key = agent.legacy_name or agent.name
        if self.append_round_steps and round_num > 1:
            label = f"{key} (P{round_num})"
            existing = next((s for s in self.steps if s["agent"] == label), None)
            if existing is not None:
                return existing
            new_st = {
                "agent": label,
                "canonical_agent": agent.name,
                "depends_on": list(agent.depends_on),
                "purpose": agent.role,
                "status": "PENDING",
                "inputs": "",
                "outputs": "",
                "error": "",
                "started_utc": None,
                "finished_utc": None,
                "seconds": None,
                "round": round_num,
            }
            self.steps.append(new_st)
            return new_st
        return next((s for s in self.steps if s["agent"] == key), None)

    def _step_by_name(self, name: str, round_num: int | None = None) -> dict[str, Any] | None:
        if self.append_round_steps and round_num is not None and round_num > 1:
            for s in reversed(self.steps):
                if s.get("round") == round_num and (
                    s["agent"] == f"{name} (P{round_num})" or s.get("canonical_agent") == name
                ):
                    return s
        return next(
            (s for s in self.steps if s["agent"] == name or s.get("canonical_agent") == name),
            None,
        )

    def _progress(self, st: dict[str, Any] | None, msg: str) -> None:
        if st is not None:
            st["outputs"] = msg
            self.on_update(self.steps)

    def _dependencies_unmet(self, agent: BaseAgent, round_num: int = 1) -> list[str]:
        unmet: list[str] = []
        for dep in agent.depends_on:
            dep_step = self._step_by_name(dep, round_num=round_num)
            if dep_step is None:
                continue
            if dep_step["status"] not in OK_STATUSES:
                unmet.append(dep)
        # Preserve safety-verification edge: Safety Agent always runs even when Optimization is BLOCKED
        if agent.legacy_name == "Constraint Safety Agent":
            opt_step = self._step_by_name("Optimization Agent", round_num=round_num)
            if opt_step is not None and opt_step["status"] == "BLOCKED":
                unmet = []
        return unmet

    def run_agent(
        self,
        agent: BaseAgent,
        reused: bool = False,
        inputs: str = "",
        round_num: int = 1,
    ) -> dict[str, Any]:
        """Execute one `BaseAgent`, updating its step record, episodes, and bus messages."""
        st = self._step(agent, round_num=round_num)
        if st is not None:
            st["inputs"] = inputs
            st["round"] = round_num

        unmet = self._dependencies_unmet(agent, round_num=round_num)
        if unmet:
            if st is not None:
                st.update(
                    status="SKIPPED",
                    error=f"Not run: {', '.join(unmet)} did not complete successfully.",
                )
                self.on_update(self.steps)
            return {"status": "SKIPPED", "request_replan": False, "replan_reason": ""}

        if reused:
            now_ts = utc_now()
            out_txt = "Reused from the parent run " + str(self.ctx.get("parent_id", ""))
            if st is not None:
                st.update(
                    status="REUSED",
                    started_utc=now_ts,
                    finished_utc=now_ts,
                    seconds=0.0,
                    outputs=out_txt,
                )
                self.on_update(self.steps)
            self.bus.publish(
                Message(
                    run_id=self.ctx["run_id"],
                    sender=agent.name,
                    receivers=["*"],
                    msg_type=MessageType.INFORM,
                    payload={"reused": True, "parent_run_id": self.ctx.get("parent_id")},
                    round=round_num,
                )
            )
            return {"status": "REUSED", "request_replan": False, "replan_reason": ""}

        if st is not None:
            st.update(status="RUNNING", started_utc=utc_now(), error="")
            self.on_update(self.steps)

        t0 = time.perf_counter()
        self.ctx["round"] = round_num
        request_replan = False
        replan_reason = ""
        final_status = "SUCCESS"

        try:
            fail_target = self.ctx.get("fail_agent")
            if fail_target and fail_target in (agent.name, agent.legacy_name):
                raise InjectedFailure(
                    f"Test failure injected into the {fail_target} (fault-injection test)."
                )
            res, episode = agent.execute_step(
                bus=self.bus,
                ctx=self.ctx,
                progress=lambda msg: self._progress(st, msg),
            )
            self.episodes.append(episode)
            final_status = res.status
            request_replan = bool(res.request_replan)
            replan_reason = res.replan_reason
            if st is not None:
                st.update(status=res.status, outputs=res.outputs)
        except Exception as exc:  # noqa: BLE001
            final_status = "FAILED"
            if st is not None:
                st.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
                st["trace"] = traceback.format_exc(limit=3)
            self.bus.publish(
                Message(
                    run_id=self.ctx["run_id"],
                    sender=agent.name,
                    receivers=["AdaptiveOrchestrator"],
                    msg_type=MessageType.WARN,
                    payload={"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                    round=round_num,
                )
            )

        if st is not None:
            st.update(finished_utc=utc_now(), seconds=round(time.perf_counter() - t0, 3))
            self.on_update(self.steps)

        return {
            "status": final_status,
            "request_replan": request_replan,
            "replan_reason": replan_reason,
        }

    def run_bounded_loop(
        self,
        agents: list[BaseAgent],
        inputs_by_agent: dict[str, str] | None = None,
        on_replan: Callable[[int, str, dict[str, Any]], bool] | None = None,
    ) -> int:
        """Execute `agents` in a bounded conditional re-plan loop up to `max_rounds` (AG-3.1, AG-3.2).

        Returns the total number of rounds executed (1..max_rounds).
        """
        inputs_map = inputs_by_agent or {}
        rounds = 0
        for round_num in range(1, self.max_rounds + 1):
            rounds = round_num
            self.rounds_executed = round_num
            replan_requested = False
            replan_reason = ""
            for agent in agents:
                outcome = self.run_agent(
                    agent,
                    reused=False,
                    inputs=inputs_map.get(agent.name, inputs_map.get(agent.legacy_name, "")),
                    round_num=round_num,
                )
                if outcome["request_replan"]:
                    replan_requested = True
                    replan_reason = outcome["replan_reason"] or "Conditional re-plan requested"
            if not replan_requested or round_num >= self.max_rounds:
                break
            if on_replan is not None and not on_replan(round_num, replan_reason, self.ctx):
                break
            self.bus.publish(
                Message(
                    run_id=self.ctx["run_id"],
                    sender="AdaptiveOrchestrator",
                    receivers=[a.name for a in agents],
                    msg_type=MessageType.REQUEST,
                    payload={
                        "action": "replan",
                        "next_round": round_num + 1,
                        "reason": replan_reason,
                    },
                    round=round_num,
                )
            )
        return rounds
