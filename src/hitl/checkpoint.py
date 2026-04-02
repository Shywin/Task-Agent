from langgraph.types import interrupt

from src.models.maestro_models import ApprovalRequest
from src.observability.logger import logger


def _make_hitl_check_node(hitl_enabled: bool):
    async def hitl_check(state: dict) -> dict:
        plan = state["execution_plan"]
        idx = state["current_task_index"]
        if idx >= len(plan.subtasks):
            return {}
        subtask = plan.subtasks[idx]
        task_id = subtask.task_id
        session_id = state["session_id"]

        # Pass through if HITL is disabled or this task doesn't need approval
        if not hitl_enabled or task_id not in plan.requires_approval:
            return {}

        # Skip if already decided (e.g. after a retry)
        if task_id in state.get("hitl_decisions", {}):
            return {}

        request = ApprovalRequest(
            task_id=task_id,
            agent=subtask.agent,
            description=subtask.description,
            reason_for_approval=(
                f"This task will perform a write/send operation via the '{subtask.agent}' agent."
            ),
        )

        logger.info("hitl.interrupt", session_id=session_id, task_id=task_id, agent=subtask.agent)

        # Suspend graph execution — caller must resume with {"approved": bool}
        decision = interrupt({"approval_request": request.model_dump()})

        approved = decision.get("approved", False)
        new_decisions = dict(state.get("hitl_decisions", {}))
        new_decisions[task_id] = approved

        if not approved:
            rejection_reason = decision.get("rejection_reason", "User rejected.")
            logger.info("hitl.rejected", session_id=session_id, task_id=task_id)
            new_results = dict(state.get("completed_results", {}))
            new_results[task_id] = f"[SKIPPED: User rejected approval for task '{task_id}'. {rejection_reason}]"
            return {
                "hitl_decisions": new_decisions,
                "completed_results": new_results,
                "pending_approval": None,
            }

        logger.info("hitl.approved", session_id=session_id, task_id=task_id)
        return {"hitl_decisions": new_decisions, "pending_approval": None}

    return hitl_check


def make_route_after_hitl():
    def route_after_hitl(state: dict) -> str:
        plan = state["execution_plan"]
        idx = state["current_task_index"]
        if idx >= len(plan.subtasks):
            return "synthesize"
        task_id = plan.subtasks[idx].task_id
        decisions = state.get("hitl_decisions", {})

        if task_id in decisions and not decisions[task_id]:
            return "skip_task"
        return "dispatch"

    return route_after_hitl
