from enum import Enum, auto


class Stage(Enum):
    INTENT = auto()
    QUERY_REWRITE = auto()
    DOC_GRADING = auto()
    REFINEMENT = auto()
    FINAL = auto()


# Policy map routing workflows to completely independent Groq, Mistral, and Morph rate pools
WORKFLOW_POLICY = {
    # 30 RPM / 14.4K RPD - Massive daily quota pool for high-frequency entry routing
    Stage.INTENT: "groq:llama-3.1-8b-instant",
    
    # 30 RPM / 1K RPD - Decoupled model limits to handle intermediate web search rewrites
    Stage.QUERY_REWRITE: "groq:openai/gpt-oss-20b",
    
    # Offloads token-heavy document ingestion entirely onto Mistral's separate infrastructure
    Stage.DOC_GRADING: "mistral:mistral-large-latest",
    
    # Uses your dedicated external Morph space to prevent local rate limit overlaps
    Stage.REFINEMENT: [
        "morph:morph-dsv4flash"  # Fixed the model identifier to match the valid endpoint configuration
    ],
    
    # 30 RPM / 1K RPD - Exceptional reasoning accuracy reserved strictly for final answer output
    Stage.FINAL: "groq:llama-3.3-70b-versatile",
}
