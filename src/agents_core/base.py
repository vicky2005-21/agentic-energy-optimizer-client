"""BaseAgent abstract contract for all upgraded and new agents (AG-1.1..AG-1.5)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from src.agents_core.bus import MessageBus
from src.agents_core.memory import AgentMemory
from src.agents_core.policy import PolicyStore
from src.agents_core.types import (
    ActionResult,
    AgentCard,
    Decision,
    Episode,
    Message,
    MessageType,
    Observation,
    Policy,
    PolicyUpdate,
    RewardRecord,
)


class BaseAgent(ABC):
    """Abstract base class implementing the perceive -> decide -> act -> reward -> learn loop."""

    name: str = "Base Agent"
    legacy_name: str = "Base Agent"
    version: str = "1.0.0"
    depends_on: list[str] = []
    role: str = ""
    inputs: list[str] = []
    outputs: list[str] = []
    learns: bool = False
    uses_memory: bool = True
    reward_spec: str = "Defined per subclass"
    safety_deterministic: bool = False

    def __init__(
        self,
        memory: AgentMemory | None = None,
        policy_store: PolicyStore | None = None,
        policy: Policy | None = None,
        connect_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.memory = memory or AgentMemory(self.name, connect_fn=connect_fn)
        self.policy_store = policy_store or PolicyStore(connect_fn=connect_fn)
        self._policy_override = policy
        self._cached_policy: Policy | None = policy

    @property
    def policy(self) -> Policy:
        if self._cached_policy is None:
            self._cached_policy = self.policy_store.get_active(
                self.name, default_params=self.default_policy_params()
            )
        return self._cached_policy

    @policy.setter
    def policy(self, value: Policy) -> None:
        self._cached_policy = value

    def refresh_policy(self) -> Policy:
        """Reload the currently active policy from PolicyStore (respecting rollbacks)."""
        if self._policy_override is not None:
            return self._policy_override
        self._cached_policy = self.policy_store.get_active(
            self.name, default_params=self.default_policy_params()
        )
        return self._cached_policy

    def default_policy_params(self) -> dict[str, Any]:
        """Return deterministic initial policy parameters seeded as version `v1`."""
        return {}

    def card(self) -> AgentCard:
        """Return an honest metadata card describing this agent (AG-3.3, Q4c)."""
        return AgentCard(
            name=self.name,
            legacy_name=self.legacy_name,
            version=self.version,
            role=self.role,
            inputs=list(self.inputs),
            outputs=list(self.outputs),
            depends_on=list(self.depends_on),
            learns=bool(self.learns),
            uses_memory=bool(self.uses_memory),
            reward_spec=self.reward_spec,
            safety_deterministic=bool(self.safety_deterministic),
        )

    @abstractmethod
    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        """Read inbox messages, shared blackboard context, and episodic/semantic memory."""

    @abstractmethod
    def decide(self, obs: Observation) -> Decision:
        """Choose among explicit options with confidence and plain-language rationale."""

    @abstractmethod
    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        """Execute the chosen decision, update `ctx`, and emit typed messages."""

    @abstractmethod
    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        """Compute delayed reward once the real or simulated day outcome is known (AG-1.2)."""

    @abstractmethod
    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update policy from rewarded episodes and persist a new policy version (AG-1.3)."""

    def explain(self, decision: Decision) -> str:
        """Return a plain-language explanation of the agent's decision."""
        suffix = " (bounded exploratory choice)" if decision.exploratory else ""
        return f"{self.name} selected '{decision.chosen.name}'{suffix}: {decision.reason}"

    def make_message(
        self,
        run_id: str,
        receivers: list[str],
        msg_type: MessageType,
        payload: dict[str, Any],
        round_num: int = 1,
    ) -> Message:
        """Helper to construct a typed Message originating from this agent."""
        return Message(
            run_id=run_id,
            sender=self.name,
            receivers=receivers,
            msg_type=msg_type,
            payload=payload,
            round=round_num,
        )

    def execute_step(
        self,
        bus: MessageBus,
        ctx: dict[str, Any],
        progress: Callable[[str], None] | None = None,
    ) -> tuple[ActionResult, Episode]:
        """Run perceive -> decide -> act, publish messages, and persist one Episode (AG-1.1)."""
        pol = self.refresh_policy()
        obs = self.perceive(bus, ctx)
        decision = self.decide(obs)
        result = self.act(decision, ctx, bus=bus, progress=progress)

        for msg in result.messages:
            bus.publish(msg)

        episode = Episode(
            run_id=obs.run_id,
            agent=self.name,
            policy_version=pol.version,
            observation=obs.summary,
            options=[opt.to_dict() for opt in decision.options],
            decision={
                **decision.to_dict(),
                "explanation": self.explain(decision),
            },
            confidence=decision.confidence,
            exploratory=decision.exploratory,
            outputs={"status": result.status, "summary": result.outputs, **result.data},
        )
        self.memory.save_episode(episode)
        return result, episode
