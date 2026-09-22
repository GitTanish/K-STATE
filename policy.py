import os
from enum import Enum, auto


class Stage(Enum):
    INTENT = auto()
    QUERY_REWRITE = auto()
    DOC_GRADING = auto()
    REFINEMENT = auto()
    FINAL = auto()


# Policy map routing workflows to environment variables or optimized Groq rate pools.
# Names match README docs; legacy aliases (STAGE_REWRITE_MODEL / STAGE_GRADING_MODEL)
# kept as fallbacks for older deployments.
WORKFLOW_POLICY = {
    # Reasoning LOW -> Qwen 3.8 27B (qwen3.6 decommissioned on Groq)
    Stage.INTENT: os.getenv("STAGE_INTENT_MODEL", "groq:qwen/qwen3.8-27b"),

    # Reasoning LOW -> Qwen 3.8 27B
    Stage.QUERY_REWRITE: os.getenv("STAGE_QUERY_REWRITE_MODEL")
        or os.getenv("STAGE_REWRITE_MODEL", "groq:qwen/qwen3.8-27b"),

    # Reasoning LOW -> Qwen 3.8 27B
    Stage.DOC_GRADING: os.getenv("STAGE_DOC_GRADING_MODEL")
        or os.getenv("STAGE_GRADING_MODEL", "groq:qwen/qwen3.8-27b"),

    # Reasoning LOW -> Qwen 3.8 27B
    Stage.REFINEMENT: os.getenv("STAGE_REFINEMENT_MODEL", "groq:qwen/qwen3.8-27b"),

    # Reasoning LOW -> Qwen 3.8 27B
    Stage.FINAL: os.getenv("STAGE_FINAL_MODEL", "groq:qwen/qwen3.8-27b"),
}
