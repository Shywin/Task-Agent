import asyncio
import sys
import uuid

# LangSmith and logging must be initialised before any LangChain imports
from src.observability.tracing import init_langsmith
from src.observability.logger import setup_logging
from src.config import settings

init_langsmith()
setup_logging(settings.log_level)

from rich.console import Console
from rich.markdown import Markdown
from rich.prompt import Confirm

from dotenv import load_dotenv
load_dotenv()

from src.agents.maestro_agent import run_maestro
from src.models.maestro_models import ApprovalRequest

console = Console()

DEFAULT_TASK = "Summarize my recent work across git and Notion"


def _prompt_user_approval(request: ApprovalRequest) -> bool:
    console.print("\n[bold yellow]⚠ APPROVAL REQUIRED[/bold yellow]")
    console.print(f"  Task   : [cyan]{request.task_id}[/cyan]")
    console.print(f"  Agent  : [cyan]{request.agent}[/cyan]")
    console.print(f"  Action : {request.description}")
    console.print(f"  Reason : {request.reason_for_approval}")
    return Confirm.ask("  Approve this action?", default=False)


def main():
    session_id = str(uuid.uuid4())

    if len(sys.argv) > 1:
        user_task = " ".join(sys.argv[1:])
    else:
        user_task = console.input("[bold cyan]Enter your task:[/bold cyan] ").strip() or DEFAULT_TASK

    console.print(
        f"\n[bold cyan]Maestro[/bold cyan] — session [dim]{session_id[:8]}[/dim] — {user_task}\n"
    )

    try:
        output = asyncio.run(
            run_maestro(user_task, session_id, approval_callback=_prompt_user_approval)
        )
        console.print(Markdown(output))
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise


if __name__ == "__main__":
    main()
