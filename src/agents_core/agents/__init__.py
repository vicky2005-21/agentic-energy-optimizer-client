"""Registry factories for core (9) and extended Phase 1–3 multi-agent sets."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.agents_core.agents.accountability_agent import AccountabilityAgent
from src.agents_core.agents.audit_memory_agent import AuditMemoryAgent
from src.agents_core.agents.carbon_agent import CarbonAgent
from src.agents_core.agents.copilot_agent import CopilotAgent
from src.agents_core.agents.cost_agent import CostAgent
from src.agents_core.agents.data_quality_agent import DataQualityAgent
from src.agents_core.agents.diagnosis_agent import DiagnosisAgent
from src.agents_core.agents.drift_monitor_agent import DriftHealthMonitorAgent
from src.agents_core.agents.feature_agent import FeatureEngineeringAgent
from src.agents_core.agents.forecasting_agent import ForecastingAgent
from src.agents_core.agents.insight_agent import InsightAgent
from src.agents_core.agents.market_signal_agent import MarketSignalAgent
from src.agents_core.agents.mediator_agent import MediatorAgent
from src.agents_core.agents.optimization_agent import OptimizationAgent
from src.agents_core.agents.preference_agent import PreferenceLearningAgent
from src.agents_core.agents.production_agent import ProductionAgent
from src.agents_core.agents.report_agent import ReportAgent
from src.agents_core.agents.risk_agent import RiskUncertaintyAgent
from src.agents_core.agents.rl_agent import RLSchedulingAgent
from src.agents_core.agents.safety_agent import SafetyAgent
from src.agents_core.registry import AgentRegistry

CORE_LEGACY_NAMES = [
    "Data Agent",
    "Feature Agent",
    "Forecasting Agent",
    "Optimization Agent",
    "Carbon Accounting Agent",
    "Constraint Safety Agent",
    "Audit Log Agent",
    "Dashboard Agent",
    "Report Agent",
]


def build_default_registry(connect_fn: Callable[[], Any] | None = None) -> AgentRegistry:
    """Instantiate and register the 9 core agents in canonical pipeline order."""
    return AgentRegistry(
        [
            DataQualityAgent(connect_fn=connect_fn),
            FeatureEngineeringAgent(connect_fn=connect_fn),
            ForecastingAgent(connect_fn=connect_fn),
            OptimizationAgent(connect_fn=connect_fn),
            AccountabilityAgent(connect_fn=connect_fn),
            SafetyAgent(connect_fn=connect_fn),
            AuditMemoryAgent(connect_fn=connect_fn),
            InsightAgent(connect_fn=connect_fn),
            ReportAgent(connect_fn=connect_fn),
        ]
    )


def build_extended_registry(connect_fn: Callable[[], Any] | None = None) -> AgentRegistry:
    """Instantiate all 20 Phase 1–5 agents (9 core + 11 Phase 2–5 agents)."""
    return AgentRegistry(
        [
            DataQualityAgent(connect_fn=connect_fn),
            FeatureEngineeringAgent(connect_fn=connect_fn),
            MarketSignalAgent(connect_fn=connect_fn),
            ForecastingAgent(connect_fn=connect_fn),
            DriftHealthMonitorAgent(connect_fn=connect_fn),
            RiskUncertaintyAgent(connect_fn=connect_fn),
            PreferenceLearningAgent(connect_fn=connect_fn),
            CostAgent(connect_fn=connect_fn),
            CarbonAgent(connect_fn=connect_fn),
            ProductionAgent(connect_fn=connect_fn),
            RLSchedulingAgent(connect_fn=connect_fn),
            MediatorAgent(connect_fn=connect_fn),
            OptimizationAgent(connect_fn=connect_fn),
            AccountabilityAgent(connect_fn=connect_fn),
            SafetyAgent(connect_fn=connect_fn),
            DiagnosisAgent(connect_fn=connect_fn),
            AuditMemoryAgent(connect_fn=connect_fn),
            CopilotAgent(connect_fn=connect_fn),
            InsightAgent(connect_fn=connect_fn),
            ReportAgent(connect_fn=connect_fn),
        ]
    )


__all__ = [
    "AccountabilityAgent",
    "AuditMemoryAgent",
    "CORE_LEGACY_NAMES",
    "CarbonAgent",
    "CopilotAgent",
    "CostAgent",
    "DataQualityAgent",
    "DiagnosisAgent",
    "DriftHealthMonitorAgent",
    "FeatureEngineeringAgent",
    "ForecastingAgent",
    "InsightAgent",
    "MarketSignalAgent",
    "MediatorAgent",
    "OptimizationAgent",
    "PreferenceLearningAgent",
    "ProductionAgent",
    "ReportAgent",
    "RiskUncertaintyAgent",
    "RLSchedulingAgent",
    "SafetyAgent",
    "build_default_registry",
    "build_extended_registry",
]
