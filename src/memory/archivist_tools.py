import uuid
from datetime import datetime, timezone

from langchain_core.tools import tool

from src.config import settings
from src.memory.chroma_store import get_collection


@tool
def store_memory(session_id: str, task_id: str, content: str, agent: str) -> str:
    """Store a task result in long-term memory for future retrieval.

    Args:
        session_id: Unique ID for the current session.
        task_id: The ID of the task whose output is being stored.
        content: The text content to embed and store.
        agent: The name of the agent that produced the content.

    Returns:
        Confirmation string with the assigned entry_id.
    """
    collection = get_collection()
    entry_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    collection.upsert(
        ids=[entry_id],
        documents=[content],
        metadatas=[{
            "session_id": session_id,
            "task_id": task_id,
            "agent": agent,
            "timestamp": timestamp,
        }],
    )
    return f"Stored memory entry {entry_id} for task {task_id}."


@tool
def retrieve_memory(query: str, n_results: int = 5) -> str:
    """Retrieve past task results semantically similar to a query.

    Args:
        query: The search query to find relevant past memories.
        n_results: Maximum number of results to return.

    Returns:
        Formatted string of matching past memory entries.
    """
    collection = get_collection()
    n_results = min(n_results, settings.retrieval_n_results)
    results = collection.query(query_texts=[query], n_results=n_results)

    if not results["documents"] or not results["documents"][0]:
        return "No relevant past memories found."

    lines = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        lines.append(
            f"[{meta.get('timestamp', '')} | task={meta.get('task_id', '')} | agent={meta.get('agent', '')}]\n{doc}"
        )
    return "\n\n---\n\n".join(lines)


@tool
def list_memories(session_id: str) -> str:
    """List all memory entries for the current session.

    Args:
        session_id: The session ID to filter by.

    Returns:
        Formatted string of all memory entries for this session.
    """
    collection = get_collection()
    results = collection.get(where={"session_id": session_id})

    if not results["documents"]:
        return f"No memories found for session {session_id}."

    lines = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        lines.append(
            f"[task={meta.get('task_id', '')} | agent={meta.get('agent', '')}]\n{doc[:300]}"
        )
    return "\n\n---\n\n".join(lines)
