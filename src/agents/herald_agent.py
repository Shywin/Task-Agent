from src.agents.base_agent import build_sub_agent_graph
from src.llm_factory import forced_tool_choice
from src.prompts.herald_prompt import get_herald_prompt


def build_herald_agent(llm, slack_tools: list):
    llm_with_tools = llm.bind_tools(slack_tools, tool_choice=forced_tool_choice())
    return build_sub_agent_graph(llm_with_tools, slack_tools, get_herald_prompt())
