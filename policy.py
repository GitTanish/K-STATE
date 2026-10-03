import os
from collections.abc import Mapping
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

def _stage_model(stage: "Stage", *env_names: str) -> str:
    """Resolve a stage model, re-reading the environment on every call.

    WORKFLOW_POLICY used to be a plain dict literal evaluated once at import.
    That makes every `os.environ["STAGE_*_MODEL"] = ...` assignment performed
    AFTER import silently inert, and the failure is invisible: the router keeps
    using the default model and the content-addressed stage cache then replays
    the earlier model's result under a fresh key, so a multi-model comparison
    reports one model's numbers once per arm.

    Confirmed in practice: a gate-reader bake-off over three models produced
    byte-identical blended scores for all three arms. Models are therefore
    resolved through this function on each access, so env overrides always win
    regardless of import order.
    """
    for name in env_names:
        value = os.getenv(name)
        if value:
            return value
    return DEFAULT_STAGE_MODEL


class _StagePolicy(Mapping):
    """WORKFLOW_POLICY, but re-resolved from the environment on every lookup.

    Behaves like the original dict for all existing callers (iteration, len,
    .get, indexing) while making runtime model overrides actually take effect.
    """

    __slots__ = ("_stages", "_overrides")

    def __init__(self, stages: dict) -> None:
        self._stages = stages
        self._overrides: dict = {}

    def __getitem__(self, stage):
        if stage in self._overrides:
            return self._overrides[stage]
        for name in self._stages[stage]:
            value = os.getenv(name)
            if value:
                return value
        return DEFAULT_STAGE_MODEL

    def __iter__(self):
        return iter(self._stages)

    def __len__(self) -> int:
        return len(self._stages)

    def __setitem__(self, stage, value: str) -> None:
        # Explicit override, used by tests and harnesses that pin a stage to a
        # literal model. Takes precedence over the environment, which is what
        # dict assignment used to do.
        self._overrides[stage] = value

    def __delitem__(self, stage) -> None:
        self._overrides.pop(stage, None)

    def clear_overrides(self) -> None:
        self._overrides.clear()

    def __repr__(self) -> str:
        return "WORKFLOW_POLICY(%r)" % {s: self[s] for s in self._stages}


WORKFLOW_POLICY = _StagePolicy({
    Stage.INTENT: ("STAGE_INTENT_MODEL",),

    Stage.QUERY_REWRITE: ("STAGE_QUERY_REWRITE_MODEL", "STAGE_REWRITE_MODEL"),

    Stage.DOC_GRADING: ("STAGE_DOC_GRADING_MODEL", "STAGE_GRADING_MODEL"),

    Stage.REFINEMENT: ("STAGE_REFINEMENT_MODEL",),

    Stage.FINAL: ("STAGE_FINAL_MODEL",),
})
