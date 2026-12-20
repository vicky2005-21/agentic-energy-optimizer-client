"""Core typed data structures for the multi-agent framework (AG-1, AG-2, AG-3)."""
from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def new_id(prefix: str) -> str:
    """Generate a compact collision-resistant identifier with a semantic prefix."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"{prefix}-{ts}-{secrets.token_hex(3)}"


class MessageType(str, Enum):
    """Typed inter-agent message performatives (AG-2.1)."""

    REQUEST = "REQUEST"
    PROPOSAL = "PROPOSAL"
    CRITIQUE = "CRITIQUE"
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    WARN = "WARN"
    INFORM = "INFORM"


@dataclass
class Message:
    """One typed message exchanged over the MessageBus (AG-2.1)."""

    run_id: str
    sender: str
    receivers: list[str]
    msg_type: MessageType
    payload: dict[str, Any] = field(default_factory=dict)
    round: int = 1
    msg_id: str = field(default_factory=lambda: new_id("MSG"))
    created_utc: str = field(default_factory=utc_now)
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "msg_id": self.msg_id,
            "run_id": self.run_id,
            "seq": self.seq,
            "round": self.round,
            "sender": self.sender,
            "receivers": list(self.receivers),
            "type": self.msg_type.value,
            "payload": self.payload,
            "created_utc": self.created_utc,
        }


@dataclass
class Option:
    """One explicit decision alternative considered by an agent."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    score: float | None = None
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Observation:
    """Perceived state assembled from messages, blackboard context, and memory."""

    run_id: str
    agent: str
    round: int = 1
    context: dict[str, Any] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    recalled_episodes: list[dict[str, Any]] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    """Chosen option plus explicit alternatives, confidence, and safety metadata."""

    chosen: Option
    options: list[Option] = field(default_factory=list)
    confidence: float = 1.0
    reason: str = ""
    exploratory: bool = False
    safety_bounds: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chosen": self.chosen.to_dict(),
            "confidence": float(self.confidence),
            "reason": self.reason,
            "exploratory": bool(self.exploratory),
            "safety_bounds": self.safety_bounds,
        }


@dataclass
class ActionResult:
    """Outcome of an agent's act() call."""

    status: str
    outputs: str
    data: dict[str, Any] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    request_replan: bool = False
    replan_reason: str = ""


@dataclass
class Episode:
    """Persisted record of one agent decision step within a run (AG-1.1)."""

    run_id: str
    agent: str
    policy_version: str
    observation: dict[str, Any]
    options: list[dict[str, Any]]
    decision: dict[str, Any]
    confidence: float
    exploratory: bool = False
    outputs: dict[str, Any] = field(default_factory=dict)
    episode_id: str = field(default_factory=lambda: new_id("EP"))
    created_utc: str = field(default_factory=utc_now)


@dataclass
class RewardRecord:
    """Delayed scalar reward and its transparent component breakdown (AG-1.2)."""

    episode_id: str
    reward: float
    components: dict[str, float] = field(default_factory=dict)
    outcome_source: str = "actual"
    computed_utc: str = field(default_factory=utc_now)


@dataclass
class Policy:
    """Versioned, rollback-capable agent parameter set (AG-1.3, GR-5)."""

    agent: str
    version: str
    params: dict[str, Any] = field(default_factory=dict)
    parent_version: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=utc_now)
    active: bool = True


@dataclass
class PolicyUpdate:
    """Audit record of a single policy learning update (GR-5)."""

    agent: str
    old_version: str
    new_version: str
    old_params: dict[str, Any]
    new_params: dict[str, Any]
    evidence: dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=utc_now)


@dataclass
class AgentCard:
    """Self-description of an agent shown on the Agent Brain / Execution pages (AG-3.3)."""

    name: str
    legacy_name: str
    version: str
    role: str
    inputs: list[str]
    outputs: list[str]
    depends_on: list[str]
    learns: bool
    uses_memory: bool
    reward_spec: str
    safety_deterministic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
