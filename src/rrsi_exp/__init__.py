"""RRSI (`arXiv:2609.24972`) Contract-Based Harness Evolution Engine."""

from rrsi_exp.contracts import (
    AgentHarness,
    ChatMessage,
    EditableComponentSpec,
    ExecResult,
    HarnessEditableState,
    LLMContextOverflowError,
    LLMProvider,
    LLMResponse,
    RolloutArtifact,
    RolloutStep,
    SandboxEnvironment,
    TrajectoryRecord,
    VerificationOutcome,
    load_harness_plugin,
)
from rrsi_exp.llm_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    SequentialReserveKeyPool,
    TierScopedLLMProvider,
)
from rrsi_exp.rrsi_optimizer import (
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
    compute_cosine_edit_budget,
    compute_rrsi_acceptance_gate,
)
from rrsi_exp.sandbox import TrialExecutor
from rrsi_exp.task_loader import TaskSpec, load_task, load_tasks_from_dir

__all__ = [
    "AgentHarness",
    "ChatMessage",
    "EditableComponentSpec",
    "ExecResult",
    "GeminiModelConfig",
    "GeminiTieredRouter",
    "HarnessEditableState",
    "LLMContextOverflowError",
    "LLMProvider",
    "LLMResponse",
    "RRSIHarnessOptimizer",
    "RRSIRegularizationConfig",
    "RolloutArtifact",
    "RolloutStep",
    "SandboxEnvironment",
    "SequentialReserveKeyPool",
    "TaskSpec",
    "TierScopedLLMProvider",
    "TrajectoryRecord",
    "TrialExecutor",
    "VerificationOutcome",
    "compute_cosine_edit_budget",
    "compute_rrsi_acceptance_gate",
    "load_harness_plugin",
    "load_task",
    "load_tasks_from_dir",
]
