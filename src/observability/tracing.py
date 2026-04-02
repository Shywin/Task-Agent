import os


def init_langsmith() -> None:
    """Activate LangSmith tracing if LANGCHAIN_TRACING_V2=true is set."""
    if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() != "true":
        return
    required = ["LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise EnvironmentError(
            f"LangSmith tracing is enabled but missing required env vars: {missing}"
        )
    os.environ.setdefault("LANGCHAIN_RUN_NAME", "maestro-run")
