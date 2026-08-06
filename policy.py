import os
from enum import Enum, auto


class Stage(Enum):
    INTENT = auto()
    QUERY_REWRITE = auto()
    DOC_GRADING = auto()
    REFINEMENT = auto()
    FINAL = auto()


# Policy map routing workflows to environment variables or optimized Groq rate pools
WORKFLOW_POLICY = {
    # Easiest task -> Llama 3.1 8B
    Stage.INTENT: os.getenv("STAGE_INTENT_MODEL", "groq:llama-3.1-8b-instant"),

    # Low reasoning -> GPT OSS 20B
    Stage.QUERY_REWRITE: os.getenv("STAGE_REWRITE_MODEL", "groq:openai/gpt-oss-20b"),

    # Low reasoning -> GPT OSS 120B
    Stage.DOC_GRADING: os.getenv("STAGE_GRADING_MODEL", "groq:openai/gpt-oss-120b"),

    # Reasoning OFF -> Qwen 3.6 27B
    Stage.REFINEMENT: os.getenv("STAGE_REFINEMENT_MODEL", "groq:qwen/qwen3.6-27b"),

    # Final synthesis -> Llama 3.3 70B
    Stage.FINAL: os.getenv("STAGE_FINAL_MODEL", "groq:llama-3.3-70b-versatile"),
}
