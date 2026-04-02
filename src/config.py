import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent.parent


def load_config() -> dict:
    config_path = ROOT_DIR / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


class Settings:
    def __init__(self):
        self._cfg = load_config()

    # Tavily
    @property
    def tavily_api_key(self) -> str:
        return os.environ["TAVILY_API_KEY"]

    # Ollama
    @property
    def ollama_base_url(self) -> str:
        return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    # Notion
    @property
    def notion_api_key(self) -> str:
        return os.environ["NOTION_API_KEY"]

    @property
    def notion_oauth_token(self) -> str:
        return os.environ["NOTION_OAUTH_TOKEN"]

    # Slack
    @property
    def slack_bot_token(self) -> str:
        return os.environ["SLACK_BOT_TOKEN"]

    @property
    def slack_team_id(self) -> str:
        return os.environ["SLACK_TEAM_ID"]

    # Git
    @property
    def git_projects(self) -> list[str]:
        paths = self._cfg.get("git", {}).get("projects", [])
        return [str(Path(p).expanduser()) for p in paths]

    @property
    def git_lookback_days(self) -> int:
        return self._cfg.get("git", {}).get("lookback_days", 1)

    # Agent
    @property
    def provider(self) -> str:
        return self._cfg.get("agent", {}).get("provider", "ollama")

    @property
    def model(self) -> str:
        return self._cfg.get("agent", {}).get("model", "llama3.2:3b")

    @property
    def temperature(self) -> int:
        return self._cfg.get("agent", {}).get("temperature", 0)

    @property
    def anthropic_api_key(self) -> str:
        return os.environ["ANTHROPIC_API_KEY"]

    @property
    def groq_api_key(self) -> str:
        return os.environ["GROQ_API_KEY"]

    # Memory (Archivist / ChromaDB)
    @property
    def chroma_persist_path(self) -> str:
        raw = self._cfg.get("memory", {}).get("persist_path", "~/.standup_maestro/chroma")
        return str(Path(raw).expanduser())

    @property
    def embedding_model(self) -> str:
        return self._cfg.get("memory", {}).get("embedding_model", "all-MiniLM-L6-v2")

    @property
    def retrieval_n_results(self) -> int:
        return self._cfg.get("memory", {}).get("retrieval_n_results", 5)

    # HITL
    @property
    def hitl_enabled(self) -> bool:
        env_override = os.environ.get("HITL_ENABLED", "").lower()
        if env_override in ("true", "1", "yes"):
            return True
        if env_override in ("false", "0", "no"):
            return False
        return self._cfg.get("hitl", {}).get("enabled", True)

    # Observability
    @property
    def log_level(self) -> str:
        return self._cfg.get("observability", {}).get("log_level", "INFO")


settings = Settings()
