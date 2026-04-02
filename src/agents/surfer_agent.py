from src.agents.base_agent import build_sub_agent_graph
from src.llm_factory import forced_tool_choice
from src.prompts.surfer_prompt import get_surfer_prompt
from src.tools.web_tool import web_search


def build_surfer_agent(llm):
    tools = [web_search]
    llm_with_tools = llm.bind_tools(tools, tool_choice=forced_tool_choice())
    return build_sub_agent_graph(llm_with_tools, tools, get_surfer_prompt())
