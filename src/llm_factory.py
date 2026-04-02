"""
LLM factory — returns the right LangChain chat model based on config.yaml agent.provider.

Supported providers
-------------------
  ollama     → ChatOllama   (local, no API key needed)
  anthropic  → ChatAnthropic (requires ANTHROPIC_API_KEY)
  groq       → ChatGroq      (requires GROQ_API_KEY)

Usage
-----
  from src.llm_factory import get_llm
  llm = get_llm()
"""

from __future__ import annotations

from src.config import settings


def get_llm():
    provider = settings.provider
    model = settings.model
    temperature = settings.temperature

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=settings.anthropic_api_key,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model,
            temperature=temperature,
            api_key=settings.groq_api_key,
        )

    raise ValueError(
        f"Unknown provider '{provider}'. "
        "Set agent.provider in config.yaml to one of: ollama, anthropic, groq"
    )


def forced_tool_choice() -> str:
    """
    Return the provider-appropriate value for 'the model must call a tool'.

    - anthropic supports "any"
    - groq / ollama only support "auto" (silently breaks with "any")
    """
    return "any" if settings.provider == "anthropic" else "auto"


# ---------------------------------------------------------------------------
# Tool schema relaxation for strict validators (Groq)
# ---------------------------------------------------------------------------

def _relax_string_arrays(node: dict) -> None:
    """
    Walk a JSON Schema dict in-place.
    Any array whose items are typed as plain "string" gets widened to
    anyOf [string, object, array] so that providers like Groq, which
    validate the model's tool-call output against the schema, don't reject
    structured values (e.g. Notion block objects) in those fields.
    """
    if not isinstance(node, dict):
        return
    if node.get("type") == "array" and isinstance(node.get("items"), dict):
        items = node["items"]
        if items.get("type") == "string":
            node["items"] = {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]}
    for v in node.values():
        if isinstance(v, dict):
            _relax_string_arrays(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    _relax_string_arrays(item)


def relax_tool_schemas(tools: list) -> list:
    """
    For providers that strictly validate tool-call output (Groq), convert
    each LangChain tool to an OpenAI-style function dict with relaxed schemas
    so string-array fields also accept objects.

    Anthropic doesn't validate strictly → return tools unchanged.
    Ollama models generally don't validate → return tools unchanged.
    """
    if settings.provider != "groq":
        return tools

    import copy

    result = []
    for tool in tools:
        try:
            raw = tool.args_schema.model_json_schema()
        except Exception:
            result.append(tool)
            continue

        params = copy.deepcopy(raw)
        params.pop("title", None)   # not needed in OpenAI schema
        _relax_string_arrays(params)

        result.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": params,
            },
        })
    return result
