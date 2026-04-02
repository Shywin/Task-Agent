# Standup Summarizer — Code Documentation

## Overview

This agent collects your daily activity from three sources — local Git repositories, Notion (via MCP), and Azure DevOps — and uses Claude (via LangGraph) to synthesize a concise standup summary printed to the console.

---

## Execution Flow

```
python main.py
      │
      ▼
  main.py::main()
      │  starts async event loop
      ▼
  src/agents/standup_agent.py::run_standup()
      │
      ├── opens Notion MCP server (npx @notionhq/notion-mcp-server)
      ├── loads Notion tools from MCP
      ├── combines with: fetch_git_activity + fetch_azure_devops_activity
      ├── builds LangGraph ReAct agent (Claude + all tools + system prompt)
      │
      ▼
  Agent thinks → calls tools → collects data → generates summary
      │
      ▼
  main.py prints summary to console via rich.Markdown
```

---

## File-by-File Breakdown

### `main.py` — Entry Point

**Purpose:** Starts the program and prints the final summary.

```python
asyncio.run(run_standup())
```

- Calls `asyncio.run()` because `run_standup()` is an `async` function (required by the MCP client).
- Imports `run_standup` from `src/agents/standup_agent.py`.
- Uses `rich.Console` + `rich.Markdown` to render the markdown-formatted summary with colors and formatting in the terminal.
- Handles `KeyboardInterrupt` (Ctrl+C) and generic exceptions gracefully.

**Connects to:** `src/agents/standup_agent.py`

---

### `src/config.py` — Settings Loader

**Purpose:** Single source of truth for all configuration. Reads from two places:
- `.env` file — secrets (API keys, tokens)
- `config.yaml` — non-secret settings (project paths, lookback days, work item types)

```python
settings = Settings()  # singleton, imported by all other modules
```

**Properties exposed:**

| Property | Source | Used By |
|---|---|---|
| `anthropic_api_key` | `.env` | `standup_agent.py` |
| `notion_api_key` | `.env` | `standup_agent.py` |
| `azure_org_url` | `.env` | `azure_devops_tool.py` |
| `azure_pat` | `.env` | `azure_devops_tool.py` |
| `azure_project` | `.env` | `azure_devops_tool.py` |
| `azure_lookback_days` | `config.yaml` | `azure_devops_tool.py` |
| `azure_work_item_types` | `config.yaml` | `azure_devops_tool.py` |
| `azure_states` | `config.yaml` | `azure_devops_tool.py` |
| `git_projects` | `config.yaml` | `git_tool.py` |
| `git_lookback_days` | `config.yaml` | `git_tool.py` |
| `model` | `config.yaml` | `standup_agent.py` |
| `temperature` | `config.yaml` | `standup_agent.py` |

**Connects to:** All `src/tools/*.py` and `src/agents/standup_agent.py`

---

### `config.yaml` — Non-Secret Configuration

**Purpose:** Controls what the agent scans, without touching code.

```yaml
git:
  projects:
    - ~/Desktop/ALL/AI Agents/Standup-summarizer  # paths to scan
  lookback_days: 1                                 # how far back to look

azure_devops:
  lookback_days: 1
  work_item_types: [Task, Bug, User Story]         # what types to fetch
  states: [Active, Resolved, Closed]               # what states to include

agent:
  model: claude-sonnet-4-6
  temperature: 0
```

- `git.projects` — add any number of local repo paths here. Supports `~` expansion.
- `lookback_days` — controls the time window for both git and Azure DevOps queries.
- Notion has no config here — it is queried dynamically by the agent via MCP tools.

**Connects to:** `src/config.py` (loaded on startup)

---

### `src/agents/standup_agent.py` — LangGraph ReAct Agent

**Purpose:** The brain of the system. Builds a custom LangGraph ReAct graph and runs it.

---

#### ReAct Loop — How It Works

ReAct (**Re**ason + **Act**) is a loop where the LLM alternates between thinking and using tools until it has enough information to answer.

```
START
  │
  ▼
[call_model]  ←─────────────────────────┐
  │                                     │
  ├── tool_calls in response? ──YES──► [call_tools]
  │                                     │
  └── NO → END                          └─── (results added to state)
```

Every iteration adds messages to `State`. The LLM always sees the full history, so it knows what it already fetched.

---

#### `State` (TypedDict)

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
```

- `messages` is the only field — it holds the entire conversation as a list of LangChain message objects (`HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`).
- `add_messages` is a **reducer**: instead of overwriting `messages` on each node return, it **appends** the new messages to the existing list. This is what makes the history accumulate across loop iterations.

---

#### Node: `call_model`

```python
messages = [SystemMessage(content=get_system_prompt())] + state["messages"]
response = await llm_with_tools.ainvoke(messages)
return {"messages": [response]}
```

- Prepends the system prompt on every call so Claude always has context.
- Sends the full message history to Claude.
- Returns an `AIMessage`. If Claude wants to call tools, `response.tool_calls` is a list of `{name, args, id}` dicts. If Claude is done, `tool_calls` is empty.

---

#### Node: `call_tools`

```python
for tc in state["messages"][-1].tool_calls:
    result = await tool.ainvoke(tc["args"])
    results.append(ToolMessage(content=str(result), tool_call_id=tc["id"], name=tc["name"]))
return {"messages": results}
```

- Reads `tool_calls` from the last `AIMessage`.
- Executes each tool with the args Claude provided.
- Wraps each result in a `ToolMessage`. The `tool_call_id` must match — this is how the LLM correlates which result came from which call.
- All `ToolMessage`s are appended to state in one go.
- Uses `await tool.ainvoke()` — works for both sync `@tool` functions (run in a thread) and async MCP tools natively.

---

#### Edge: `should_continue`

```python
def should_continue(state: State) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "call_tools"
    return END
```

- Runs after every `call_model` execution.
- Checks if the last `AIMessage` has tool calls.
- Returns either `"call_tools"` (continue loop) or `END` (exit graph).

---

#### `build_graph(llm_with_tools, tools)`

Wires up the nodes and edges into a compiled LangGraph:

```python
graph = StateGraph(State)
graph.add_node("call_model", ...)
graph.add_node("call_tools", ...)
graph.set_entry_point("call_model")
graph.add_conditional_edges("call_model", should_continue, {...})
graph.add_edge("call_tools", "call_model")   # always loop back
return graph.compile()
```

- `add_conditional_edges` — routes based on what `should_continue` returns.
- `add_edge("call_tools", "call_model")` — tools always feed back to the model, unconditionally.
- `compile()` — freezes the graph into an executable runnable.

---

#### `_notion_mcp_config() → dict`

Builds the MCP server config for Notion:

```python
{
    "notion": {
        "command": "npx",
        "args": ["-y", "@notionhq/notion-mcp-server"],
        "env": {"OPENAPI_MCP_HEADERS": '{"Authorization": "Bearer <key>", "Notion-Version": "..."}'},
        "transport": "stdio",
    }
}
```

- Spawns the Notion MCP server as a local subprocess via `npx`.
- Communicates over **stdio** (standard input/output pipe).
- The `OPENAPI_MCP_HEADERS` env var passes your Notion API key to the MCP server process.

---

#### `run_standup() → str` (async)

Orchestrates everything:

1. Creates `ChatAnthropic` LLM from settings.
2. Opens MCP connection — starts the Notion MCP subprocess, alive for the duration.
3. Loads Notion tools via `mcp_client.get_tools()`.
4. Combines all tools: `[fetch_git_activity, fetch_azure_devops_activity] + notion_tools`.
5. Calls `llm.bind_tools(all_tools)` — attaches tool schemas to the LLM so Claude knows their names, descriptions, and input formats.
6. Builds and runs the graph via `graph.ainvoke(...)`.
7. Returns `result["messages"][-1].content` — the final `AIMessage` text (the standup summary).

**Connects to:**
- `src/config.py` — API keys and model settings
- `src/tools/git_tool.py` — `fetch_git_activity`
- `src/tools/azure_devops_tool.py` — `fetch_azure_devops_activity`
- `src/prompts/standup_prompt.py` — `get_system_prompt()`
- External: Notion MCP server subprocess (via `npx`)

---

### `src/tools/git_tool.py` — Git Tool

**Purpose:** Scans local git repositories and returns recent commits.

#### `fetch_git_activity(lookback_days: int = None) → str`

Decorated with `@tool` — this registers it as a LangChain tool the agent can call.

Step-by-step:

1. Reads `git.projects` paths from `settings` and expands `~`.
2. For each path:
   - Checks if the directory exists.
   - Opens it as a git repo using `git.Repo(path, search_parent_directories=True)` — the `search_parent_directories=True` means it works even if you point to a subdirectory of a repo.
   - Filters commits to only those after `now - lookback_days`.
   - Formats each commit as: `timestamp | author: commit message`.
3. Returns all results as a single string (one block per repo).

**Output example:**
```
[Standup-summarizer] 3 commit(s) in last 1 day(s):
  - 2026-03-06 09:15 | Shywin: add azure devops tool
  - 2026-03-06 08:50 | Shywin: init project structure
```

**Connects to:** `src/config.py` (for project paths and lookback days)

---

### `src/tools/azure_devops_tool.py` — Azure DevOps Tool

**Purpose:** Queries Azure DevOps work items updated recently using WIQL (Work Item Query Language).

#### `_get_client() → WorkItemTrackingClient`

- Authenticates using a **Personal Access Token (PAT)** via `BasicAuthentication("", pat)` — the empty string is the username (PAT auth ignores it).
- Creates a `Connection` to your Azure DevOps org URL.
- Returns the `WorkItemTrackingClient` for querying work items.

#### `fetch_azure_devops_activity(lookback_days: int = None) → str`

Decorated with `@tool`.

Step-by-step:

1. Calculates the `since` timestamp (UTC).
2. Builds a **WIQL query** — SQL-like syntax specific to Azure DevOps:
   ```sql
   SELECT ... FROM WorkItems
   WHERE [System.TeamProject] = 'standup-agent'
     AND [System.WorkItemType] IN ('Task', 'Bug', 'User Story')
     AND [System.State] IN ('Active', 'Resolved', 'Closed')
     AND [System.ChangedDate] >= '2026-03-05T...'
   ORDER BY [System.ChangedDate] DESC
   ```
3. Calls `query_by_wiql()` — returns only IDs (lightweight).
4. Calls `get_work_items(ids, fields=[...])` with the IDs to fetch full field data (capped at 50 items).
5. Formats each item as: `[Type] #id | Title | State | Assigned: name | Changed: date`

**Output example:**
```
[Azure DevOps] 2 work item(s) updated in last 1 day(s):
  - [Task] #42 | Set up LangGraph agent | Active | Assigned: Shywin | Changed: 2026-03-06 10:00
  - [Bug] #38 | Fix MCP connection | Resolved | Assigned: Shywin | Changed: 2026-03-06 09:30
```

**Connects to:** `src/config.py` (for org URL, PAT, project name, types, states, lookback days)

---

### `src/prompts/standup_prompt.py` — System Prompt

**Purpose:** Defines the agent's persona and output format.

#### `get_system_prompt() → str`

- Injects today's date dynamically using `date.today()`.
- Returns the full system prompt string that instructs Claude to:
  - Use all available tools to gather data
  - Synthesize (not copy verbatim) the raw data
  - Output in the standard standup format: **Did / Doing / Blockers**

This string is passed as the `prompt` argument to `create_react_agent()`.

**Connects to:** `src/agents/standup_agent.py`

---

## Data Flow Diagram

```
.env ──────────────────────────────────────────┐
config.yaml ───────────────────────────────────┤
                                               ▼
                                         src/config.py (settings)
                                               │
               ┌───────────────────────────────┼──────────────────────┐
               ▼                               ▼                      ▼
     git_tool.py                  azure_devops_tool.py       standup_agent.py
     (GitPython)                  (azure-devops SDK)              │
          │                               │               ┌─────────┴──────────┐
          │  raw commit strings           │  raw WIQL     │                    │
          └───────────────────────────────┘  results      │   Notion MCP       │
                          │                               │   (npx subprocess) │
                          │                               │   notion-search     │
                          │                               │   notion-fetch ...  │
                          └───────────────────────────────┘
                                          │
                                          ▼
                              LangGraph ReAct Agent
                              (Claude claude-sonnet-4-6)
                              + standup_prompt.py
                                          │
                                          ▼ markdown string
                                       main.py
                                          │
                                          ▼
                                  Console Output (rich)
```

---

## Tool Registration: How the Agent Knows What to Call

LangGraph's `create_react_agent` receives a list of tools. Each tool is a Python function decorated with `@tool` (for git and Azure DevOps) or a tool object from the MCP client (for Notion).

The `@tool` decorator does three things:
1. Uses the **function name** as the tool name the LLM sees
2. Uses the **docstring** as the tool description the LLM uses to decide when to call it
3. Uses the **type-annotated parameters** as the tool's input schema

This is why the docstrings are important — Claude reads them to decide which tool to use and when.

---

## Setup Reference

```bash
# Install Python dependencies
pip install -r requirements.txt

# Ensure Node.js is available (for Notion MCP server)
node --version  # must be 18+

# Configure credentials
cp .env.example .env
# Fill in: ANTHROPIC_API_KEY, NOTION_API_KEY,
#          AZURE_DEVOPS_ORG_URL, AZURE_DEVOPS_PAT, AZURE_DEVOPS_PROJECT

# Configure git project paths in config.yaml (git.projects)

# Run
python main.py
```
