"""MessageBus delivery, ordering, persistence, and bounded rounds tests (T-6)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.agents_core.base import BaseAgent
from src.agents_core.bus import InMemoryMessageBus, MessageBus
from src.agents_core.orchestrator import AdaptiveOrchestrator
from src.agents_core.registry import AgentRegistry
from src.agents_core.types import (
    ActionResult,
    Decision,
    Message,
    MessageType,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
)
from src.product import store


class _LoopingAgent(BaseAgent):
    name = "Loop Test Agent"
    legacy_name = "Loop Test Agent"
    depends_on = []
    role = "Test bounded replanning"

    def __init__(self, stop_on_round: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self.stop_on_round = stop_on_round
        self.seen_rounds: list[int] = []

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        return Observation(run_id=ctx["run_id"], agent=self.name, round=int(ctx.get("round", 1)))

    def decide(self, obs: Observation) -> Decision:
        opt = Option(name=f"round_{obs.round}")
        return Decision(chosen=opt, options=[opt], confidence=1.0, reason="Test round")

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        r = int(ctx.get("round", 1))
        self.seen_rounds.append(r)
        want_replan = self.stop_on_round is None or r < self.stop_on_round
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["AdaptiveOrchestrator"],
            msg_type=MessageType.PROPOSAL if not want_replan else MessageType.CRITIQUE,
            payload={"round": r},
            round_num=r,
        )
        return ActionResult(
            status="SUCCESS",
            outputs=f"Completed round {r}",
            data={"round": r},
            messages=[msg],
            request_replan=want_replan,
            replan_reason="Need refinement" if want_replan else "",
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        return None

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None


def test_message_bus_delivery_ordering_and_persistence(tmp_path):
    """Pub/sub delivery, strict per-run seq ordering, filtering, and reload from SQLite (T-6)."""
    old_db = store.DB_PATH
    store.DB_PATH = tmp_path / "bus.db"
    try:
        bus = InMemoryMessageBus(persist=True)
        received_a: list[Message] = []
        received_all: list[Message] = []
        bus.subscribe("AgentA", received_a.append)
        bus.subscribe("*", received_all.append)

        types = list(MessageType)
        for idx, mt in enumerate(types, start=1):
            bus.publish(
                Message(
                    run_id="RUN-BUS-1",
                    sender="SenderX" if idx % 2 else "SenderY",
                    receivers=["AgentA"] if idx % 2 else ["AgentB"],
                    msg_type=mt,
                    payload={"step": idx},
                    round=1 if idx <= 4 else 2,
                )
            )

        assert len(received_all) == len(types)
        assert len(received_a) == 4  # odd indices 1, 3, 5, 7
        hist = bus.history("RUN-BUS-1")
        assert [m.seq for m in hist] == list(range(1, len(types) + 1))
        assert [m.msg_type for m in hist] == types

        # Filtering by round, sender, and type
        assert len(bus.inbox("RUN-BUS-1", "AgentA", round_num=1)) == 2
        assert len(bus.inbox("RUN-BUS-1", "AgentA", round_num=2)) == 2
        assert len(bus.history("RUN-BUS-1", msg_type=MessageType.REJECT)) == 1
        assert len(bus.history("RUN-BUS-1", sender="SenderY")) == 3

        # Simulate restart: clear memory cache and reload from SQLite
        bus.clear_run("RUN-BUS-1")
        bus2 = InMemoryMessageBus(persist=True)
        reloaded = bus2.history("RUN-BUS-1")
        assert len(reloaded) == len(types)
        assert [m.seq for m in reloaded] == list(range(1, len(types) + 1))
        assert [m.msg_type for m in reloaded] == types
        assert [m.payload["step"] for m in reloaded] == list(range(1, len(types) + 1))
    finally:
        store.DB_PATH = old_db


def test_orchestrator_bounded_replan_rounds(tmp_path):
    """Conditional re-planning must terminate cleanly at max_rounds (AG-3.1, AG-3.2, T-6)."""
    old_db = store.DB_PATH
    store.DB_PATH = tmp_path / "rounds.db"
    try:
        # Case 1: agent keeps asking to replan -> hard-capped at max_rounds=3
        a1 = _LoopingAgent(stop_on_round=None)
        reg1 = AgentRegistry([a1])
        bus1 = InMemoryMessageBus(persist=True)
        orch1 = AdaptiveOrchestrator(reg1, bus=bus1, max_rounds=3)
        orch1.ctx["run_id"] = "RUN-CAP-3"
        rounds_run = orch1.run_bounded_loop([a1])
        assert rounds_run == 3
        assert a1.seen_rounds == [1, 2, 3]
        reqs = bus1.history("RUN-CAP-3", msg_type=MessageType.REQUEST)
        assert len(reqs) == 2  # replan requests after round 1 and round 2

        # Case 2: agent converges on round 2 -> stops early without wasting round 3
        a2 = _LoopingAgent(stop_on_round=2)
        reg2 = AgentRegistry([a2])
        bus2 = InMemoryMessageBus(persist=True)
        orch2 = AdaptiveOrchestrator(reg2, bus=bus2, max_rounds=3)
        orch2.ctx["run_id"] = "RUN-STOP-2"
        rounds_run2 = orch2.run_bounded_loop([a2])
        assert rounds_run2 == 2
        assert a2.seen_rounds == [1, 2]
        assert len(bus2.history("RUN-STOP-2", msg_type=MessageType.REQUEST)) == 1
    finally:
        store.DB_PATH = old_db
