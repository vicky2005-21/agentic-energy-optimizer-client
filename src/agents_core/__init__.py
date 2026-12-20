"""Multi-agent core framework for the Energy Scheduling Assistant (AG-1..AG-4)."""
from __future__ import annotations

from src.agents_core.base import BaseAgent
from src.agents_core.bus import InMemoryMessageBus, MessageBus
from src.agents_core.memory import AgentMemory
from src.agents_core.migrations import apply_migrations, backfill_hash_chain, verify_chain
from src.agents_core.orchestrator import AdaptiveOrchestrator, InjectedFailure, OK_STATUSES
from src.agents_core.policy import PolicyStore
from src.agents_core.registry import AgentRegistry
from src.agents_core.rewards import (
    record_feedback,
    record_outcome,
    run_learning_cycle,
    score_run_episodes,
)
from src.agents_core.types import (
    ActionResult,
    AgentCard,
    Decision,
    Episode,
    Message,
    MessageType,
    Observation,
    Option,
    Policy,
    PolicyUpdate,
    RewardRecord,
)

__all__ = [
    "ActionResult",
    "AdaptiveOrchestrator",
    "AgentCard",
    "AgentMemory",
    "AgentRegistry",
    "BaseAgent",
    "Decision",
    "Episode",
    "InMemoryMessageBus",
    "InjectedFailure",
    "Message",
    "MessageBus",
    "MessageType",
    "OK_STATUSES",
    "Observation",
    "Option",
    "Policy",
    "PolicyStore",
    "PolicyUpdate",
    "RewardRecord",
    "apply_migrations",
    "backfill_hash_chain",
    "record_feedback",
    "record_outcome",
    "run_learning_cycle",
    "score_run_episodes",
    "verify_chain",
]
