# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Agent

```bash
python main.py
```

Requires Node.js 18+ on PATH (for the Notion MCP subprocess via `npx`).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in API keys
# edit config.yaml — add git project paths under git.projects
```

## Architecture

This is a **LangGraph ReAct agent** that generates a daily standup summary by pulling data from three sources and synthesizing it with Claude.

### Execution Flow

```
main.py → run_standup() (async)
  ├── Spawns Notion MCP server (npx @notionhq/notion-mcp-server) via stdio
  ├── Loads Notion tools from MCP client
  ├── Combines with: fetch_git_activity + fetch_azure_devops_activity
  └── Runs LangGraph ReAct loop → returns markdown summary string
```

### LangGraph ReAct Loop (`src/agents/standup_agent.py`)

The graph has two nodes and one conditional edge:

- **`call_model`** — sends full message history + system prompt to Claude; returns `AIMessage`
- **`call_tools`** — executes all tool calls from the last `AIMessage`; wraps results in `ToolMessage`
- **`should_continue`** — routes back to `call_tools` if Claude requested tool calls, or to `END` if done

State is a single `messages: list` field using the `add_messages` reducer (appends, never overwrites).

### Tools

| Tool | Location | Mechanism |
|---|---|---|
| `fetch_git_activity` | `src/tools/git_tool.py` | GitPython — iterates commits on configured repo paths |
| `fetch_azure_devops_activity` | `src/tools/azure_devops_tool.py` | WIQL query via azure-devops SDK |
| Notion tools (dynamic) | loaded at runtime | Notion MCP server subprocess via `langchain-mcp-adapters` |

The `@tool` decorator's **docstring** is what Claude reads to decide when to call each tool — keep docstrings accurate.

### Configuration Split

- **`.env`** — secrets: `ANTHROPIC_API_KEY`, `NOTION_API_KEY`, `AZURE_DEVOPS_ORG_URL`, `AZURE_DEVOPS_PAT`, `AZURE_DEVOPS_PROJECT`
- **`config.yaml`** — non-secrets: git project paths, lookback days, Azure work item types/states, model name

`src/config.py` exposes a `settings` singleton imported by all modules.

### Notion Integration

Notion is accessed exclusively via MCP (not the notion-client library). The agent spawns `@notionhq/notion-mcp-server` as a subprocess and the available Notion tools are discovered dynamically at runtime — no static Notion tool code exists in `src/tools/`.

### Output

The final `AIMessage` content (markdown string) is rendered to the console using `rich.Markdown`.
