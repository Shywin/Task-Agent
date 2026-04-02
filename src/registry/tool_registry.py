from src.models.maestro_models import ToolEntry


class ToolRegistry:
    def __init__(self):
        self._entries: dict[str, ToolEntry] = {}

    def register(self, entry: ToolEntry) -> None:
        self._entries[entry.name] = entry

    def get(self, name: str) -> ToolEntry | None:
        return self._entries.get(name)

    def get_by_agent(self, agent: str) -> list[ToolEntry]:
        return [e for e in self._entries.values() if e.agent_owner == agent]

    def get_destructive_tools(self) -> list[ToolEntry]:
        return [e for e in self._entries.values() if e.is_destructive]

    def clear(self) -> None:
        self._entries.clear()

    def describe_for_prompt(self) -> str:
        """Return a markdown table of all registered tools."""
        if not self._entries:
            return "(no tools registered)"
        lines = [
            "| Tool | Agent | Destructive | Requires Approval |",
            "|------|-------|-------------|-------------------|",
        ]
        for e in self._entries.values():
            lines.append(
                f"| {e.name} | {e.agent_owner} | {'yes' if e.is_destructive else 'no'} "
                f"| {'yes' if e.requires_approval else 'no'} |"
            )
        return "\n".join(lines)


# Singleton — re-populated each time run_maestro() is called
tool_registry = ToolRegistry()
