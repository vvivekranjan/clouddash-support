import asyncio
import os
import sys
import click
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

from agents.orchestrator import Orchestrator
from models.conversation import ConversationState
from logging_utils import log_session_summary

console = Console()

@click.command()
@click.option('--model', help='OpenRouter model string')
@click.option('--session', help='Resume a saved session by trace_id')
@click.option('--verbose', is_flag=True, help='Print JSON logs to stderr')
def chat(model, session, verbose):
    """Start the CloudDash Support CLI chat."""
    asyncio.run(main(model, session, verbose))

async def main(model_name, session_id, verbose):
    """Main CLI logic."""
    console.print(Panel.fit(
        "[bold blue]CloudDash Multi-Agent Support System[/bold blue]\n"
        "Type '/quit' or '/exit' to end the session.\n"
        "Commands: /history, /trace, /reset",
        border_style="blue"
    ))
    
    # Initialize orchestrator
    try:
        orchestrator = Orchestrator()
    except Exception as e:
        console.print(f"[bold red]Error initializing system:[/bold red] {e}")
        return
        
    # Load session or create new
    if session_id:
        try:
            state = ConversationState.load(session_id)
            console.print(f"[yellow]Resumed session: {session_id}[/yellow]")
        except FileNotFoundError:
            console.print(f"[bold red]Session {session_id} not found. Starting new session.[/bold red]")
            state = ConversationState()
    else:
        state = ConversationState()
        
    if model_name:
        state.session.model = model_name
        
    console.print(f"[dim]Trace ID: {state.session.trace_id}[/dim]")
    
    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")
            
            # Handle commands
            if user_input.lower() in ('/quit', '/exit', 'quit', 'exit'):
                break
            elif user_input.lower() == '/history':
                console.print(Markdown(state.get_history_summary()))
                continue
            elif user_input.lower() == '/trace':
                console.print(f"Trace ID: [bold blue]{state.session.trace_id}[/bold blue]")
                continue
            elif user_input.lower() == '/reset':
                state = ConversationState()
                console.print("[yellow]Session reset.[/yellow]")
                continue
                
            if not user_input.strip():
                continue
                
            with console.status("[bold yellow]Thinking...[/bold yellow]", spinner="dots"):
                response_text = await orchestrator.process_turn(state, user_input)
                
            # Display response
            console.print("\n[bold blue]CloudDash Support[/bold blue]")
            console.print(Panel(Markdown(response_text), border_style="blue"))
            
            # Print citations if available for the last turn
            last_turn = state.turns[-1] if state.turns else None
            if last_turn and last_turn.role == "assistant" and last_turn.kb_articles_cited:
                citations = "\n".join([f"- {cite}" for cite in last_turn.kb_articles_cited])
                console.print(f"[dim]Sources:\n{citations}[/dim]")
                
            # Save after each turn for persistence
            state.save()
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"\n[bold red]An error occurred:[/bold red] {e}")
            if verbose:
                console.print_exception()

    # Graceful exit
    console.print("\n[yellow]Saving session and exiting...[/yellow]")
    save_path = state.save()
    
    log_session_summary(
        state.session.trace_id, 
        state.session.total_tokens, 
        state.session.agents_invoked, 
        state.session.handover_count
    )
    
    console.print(Panel.fit(
        f"[bold green]Session Summary[/bold green]\n"
        f"Trace ID: {state.session.trace_id}\n"
        f"Turns: {len(state.turns) // 2}\n"
        f"Agents: {', '.join(state.session.agents_invoked)}\n"
        f"Tokens: {state.session.total_tokens}\n"
        f"Log saved: {save_path}",
        border_style="green"
    ))

if __name__ == "__main__":
    if not os.environ.get("OPENROUTER_API_KEY"):
        console.print("[bold red]Warning: OPENROUTER_API_KEY is not set. Responses will be simulated.[/bold red]")
    chat()
