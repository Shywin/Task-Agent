from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from src.config import settings

_tavily = TavilySearch(
    api_key=settings.tavily_api_key,
    max_results=5,
)


@tool
def web_search(query: str) -> str:
    """Search the web for up-to-date information. Use this for any research task."""
    return _tavily.invoke(query)