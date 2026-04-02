from src.agents.base_agent import build_sub_agent_graph
from src.prompts.mouli_prompt import get_mouli_prompt


def build_mouli_agent(llm):
    tools = []
    llm_with_tools = llm.bind_tools(tools)
    return build_sub_agent_graph(llm_with_tools, tools, get_mouli_prompt())
