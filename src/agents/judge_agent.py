from langchain_core.messages import HumanMessage, SystemMessage

from src.models.maestro_models import JudgeVerdict
from src.prompts.judge_prompt import get_judge_prompt
from src.observability.logger import logger


def _make_judge_node(llm):
    validator = llm.with_structured_output(JudgeVerdict)

    async def judge_node(state: dict) -> dict:
        plan = state["execution_plan"]
        idx = state["current_task_index"]
        subtask = plan.subtasks[idx]
        task_id = subtask.task_id
        output = state["completed_results"].get(task_id, "")

        logger.info("judge.start", session_id=state["session_id"], task_id=task_id)

        # Extract ToolMessage contents from message history for grounding check
        tool_results = [
            m.content for m in state.get("messages", [])
            if getattr(m, "type", "") == "tool"
        ]
        tool_results_text = (
            "\n".join(tool_results) if tool_results else "(no tool calls observed in message history)"
        )

        prompt = (
            f"Task ID: {task_id}\n"
            f"Task description: {subtask.description}\n\n"
            f"Agent output:\n{output}\n\n"
            f"Tool results that were actually returned during this task:\n"
            f"{tool_results_text}\n\n"
            f"Evaluate the agent output using the criteria in your system prompt. "
            f"Assign task_id='{task_id}'."
        )

        verdict: JudgeVerdict = await validator.ainvoke([
            SystemMessage(content=get_judge_prompt()),
            HumanMessage(content=prompt),
        ])

        # Ensure task_id is correct regardless of what the model returns
        verdict = JudgeVerdict(
            task_id=task_id,
            passed=verdict.passed,
            feedback=verdict.feedback,
            score=verdict.score,
            hallucination_flags=verdict.hallucination_flags,
            missing_tool_calls=verdict.missing_tool_calls,
            suggested_retry_instruction=verdict.suggested_retry_instruction,
        )

        logger.info(
            "judge.done",
            session_id=state["session_id"],
            task_id=task_id,
            passed=verdict.passed,
            score=verdict.score,
        )
        return {"last_validation": verdict}

    return judge_node
