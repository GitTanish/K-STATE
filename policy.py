import os
from enum import Enum, auto


class Stage(Enum):
    INTENT = auto()
    QUERY_REWRITE = auto()
    DOC_GRADING = auto()
    REFINEMENT = auto()
    FINAL = auto()


# Policy map routing workflows to environment variables or rate pools.
# Names match README docs; legacy aliases (STAGE_REWRITE_MODEL / STAGE_GRADING_MODEL)
# kept as fallbacks for older deployments.
#
# DEFAULT MODEL: aicredits:openai/gpt-4o-mini (owner decision 2026-09-27).
# These defaults previously read groq:qwen/qwen3.8-27b, which meant EVERY quality
# number in this project was measured on a model the system did not ship with -
# the whole evaluation ran gpt-4o-mini. Worse, the Groq key was expired
# (HTTP 401), so the graph could not run at all: 41 of 44 cases fell through to
# the domain-classification failure fallback. Owner confirmed 4o-mini is the
# intended production model, so the stale defaults are repointed.
#
# Override per stage with the STAGE_*_MODEL variables; the legacy aliases still work.
DEFAULT_STAGE_MODEL = "aicredits:openai/gpt-4o-mini"

WORKFLOW_POLICY = {
    Stage.INTENT: os.getenv("STAGE_INTENT_MODEL", DEFAULT_STAGE_MODEL),

    Stage.QUERY_REWRITE: os.getenv("STAGE_QUERY_REWRITE_MODEL")
        or os.getenv("STAGE_REWRITE_MODEL", DEFAULT_STAGE_MODEL),

    Stage.DOC_GRADING: os.getenv("STAGE_DOC_GRADING_MODEL")
        or os.getenv("STAGE_GRADING_MODEL", DEFAULT_STAGE_MODEL),

    Stage.REFINEMENT: os.getenv("STAGE_REFINEMENT_MODEL", DEFAULT_STAGE_MODEL),

    Stage.FINAL: os.getenv("STAGE_FINAL_MODEL", DEFAULT_STAGE_MODEL),
}
