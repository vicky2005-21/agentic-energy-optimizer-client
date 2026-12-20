"""Agent registry and AgentCard catalog (AG-3.3)."""
from __future__ import annotations

from collections.abc import Iterable

from src.agents_core.base import BaseAgent
from src.agents_core.types import AgentCard


class AgentRegistry:
    """Ordered registry of agents supporting lookup by canonical or legacy name."""

    def __init__(self, agents: Iterable[BaseAgent] | None = None) -> None:
        self._agents: list[BaseAgent] = []
        self._by_name: dict[str, BaseAgent] = {}
        self._by_legacy: dict[str, BaseAgent] = {}
        if agents:
            for agent in agents:
                self.register(agent)

    def register(self, agent: BaseAgent) -> None:
        if agent.name in self._by_name:
            raise ValueError(f"Duplicate agent name registered: {agent.name}")
        self._agents.append(agent)
        self._by_name[agent.name] = agent
        if agent.legacy_name:
            self._by_legacy[agent.legacy_name] = agent

    def get(self, name: str) -> BaseAgent:
        if name in self._by_name:
            return self._by_name[name]
        if name in self._by_legacy:
            return self._by_legacy[name]
        raise KeyError(f"Agent '{name}' is not registered.")

    def __contains__(self, name: str) -> bool:
        return name in self._by_name or name in self._by_legacy

    def all(self) -> list[BaseAgent]:
        return list(self._agents)

    def cards(self) -> list[AgentCard]:
        """Return AgentCard metadata for every registered agent (AG-3.3)."""
        return [a.card() for a in self._agents]
