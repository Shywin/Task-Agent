from src.agents.base_agent import build_sub_agent_graph
from src.llm_factory import forced_tool_choice
from src.prompts.scribe_prompt import get_scribe_prompt


def build_scribe_agent(llm, notion_tools: list):
    llm_with_tools = llm.bind_tools(notion_tools, tool_choice=forced_tool_choice())
    return build_sub_agent_graph(llm_with_tools, notion_tools, get_scribe_prompt())
