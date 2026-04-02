from datetime import datetime, timezone

from src.memory.archivist_tools import retrieve_memory, store_memory
from src.models.maestro_models import ArchivistContext, MemoryEntry
from src.observability.logger import logger


async def archivist_retrieve_node(state: dict) -> dict:
    """Query ChromaDB for context relevant to the current user task."""
    user_task = state["user_task"]
    session_id = state["session_id"]

    logger.info("archivist.retrieve.start", session_id=session_id, query=user_task[:100])

    try:
        raw = await retrieve_memory.ainvoke({"query": user_task, "n_results": 5})
    except Exception as e:
        logger.warning("archivist.retrieve.error", error=str(e))
        raw = ""

    if not raw or raw.startswith("No relevant"):
        context = ArchivistContext(relevant_memories=[], summary="No relevant past context found.")
    else:
        context = ArchivistContext(
            relevant_memories=[],
            summary=f"Past relevant context:\n{raw}",
        )

    logger.info("archivist.retrieve.done", session_id=session_id, has_context=bool(context.summary))
    return {"archivist_context": context}


async def archivist_store_node(state: dict) -> dict:
    """Persist all completed sub-agent results to ChromaDB."""
    session_id = state["session_id"]
    completed = state.get("completed_results", {})
    plan = state.get("execution_plan")

    logger.info("archivist.store.start", session_id=session_id, task_count=len(completed))

    for task_id, content in completed.items():
        if content.startswith("[SKIPPED"):
            continue
        agent = "unknown"
        if plan:
            subtask = next((s for s in plan.subtasks if s.task_id == task_id), None)
            if subtask:
                agent = subtask.agent
        try:
            await store_memory.ainvoke({
                "session_id": session_id,
                "task_id": task_id,
                "content": content,
                "agent": agent,
            })
        except Exception as e:
            logger.warning("archivist.store.error", task_id=task_id, error=str(e))

    logger.info("archivist.store.done", session_id=session_id)
    return {"memory_stored": True}
