"""Interactive console REPL for the neuro-symbolic AI system."""

import sys
from pathlib import Path
from typing import Optional
import yaml
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.init_performance import init_performance_settings
from orchestrator.orchestrator_service import OrchestratorService
from knowledge_base.ingest import DocumentIngestion
from utils.logging import setup_logging, suppress_third_party_logs

console = Console()


class AIConsole:
    """Interactive console for the AI system."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the console.
        
        Args:
            config_path: Path to configuration file (default: config.yaml)
        """
        # Initialize performance settings FIRST (before loading any models)
        console.print("[bold cyan]Initializing performance settings...[/bold cyan]")
        
        # Load config to get performance settings
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        perf_config = config.get('performance', {})
        num_threads = perf_config.get('num_threads', None)
        enable_mps_fallback = perf_config.get('enable_mps_fallback', True)
        
        init_performance_settings(num_threads=num_threads, enable_mps_fallback=enable_mps_fallback)
        
        # Setup logging (quiet mode for console)
        setup_logging(level="WARNING", console_output=False, log_file="logs/console.log")
        suppress_third_party_logs()
        
        # Initialize services
        console.print("[bold green]Initializing AI system...[/bold green]")
        self.orchestrator = OrchestratorService(config_path=config_path)
        self.knowledge_base = DocumentIngestion(config_path=config_path)
        
        self.conversation_history = []
        
        console.print("[bold green]✓ System ready![/bold green]\n")
    
    def print_help(self):
        """Print help message."""
        help_text = """
# Available Commands

- `/help` - Show this help message
- `/ingest <file_path>` - Ingest a document into knowledge base
- `/search <query>` - Search the knowledge base
- `/stats` - Show system statistics
- `/clear` - Clear conversation history
- `/exit` or `/quit` - Exit the console

# Usage

Simply type your question or request, and the AI will route it to the appropriate specialist model.

## Examples

- "Summarize this text: ..."
- "Write a Python function to calculate prime numbers"
- "Solve: 3x + 7 = 22"
- "What does the documentation say about API keys?"
"""
        console.print(Markdown(help_text))
    
    def handle_command(self, command: str) -> bool:
        """
        Handle special commands.
        
        Args:
            command: Command string
        
        Returns:
            True if should continue, False if should exit
        """
        parts = command.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        
        if cmd in ['/exit', '/quit']:
            console.print("[bold yellow]Goodbye![/bold yellow]")
            return False
        
        elif cmd == '/help':
            self.print_help()
        
        elif cmd == '/ingest':
            if not args:
                console.print("[red]Error: Please provide a file path[/red]")
            else:
                self.ingest_file(args)
        
        elif cmd == '/search':
            if not args:
                console.print("[red]Error: Please provide a search query[/red]")
            else:
                self.search_knowledge_base(args)
        
        elif cmd == '/stats':
            self.show_stats()
        
        elif cmd == '/clear':
            self.conversation_history.clear()
            console.print("[green]Conversation history cleared[/green]")
        
        else:
            console.print(f"[red]Unknown command: {cmd}[/red]")
            console.print("Type /help for available commands")
        
        return True
    
    def ingest_file(self, file_path: str):
        """Ingest a file into the knowledge base."""
        try:
            console.print(f"[yellow]Ingesting file: {file_path}[/yellow]")
            
            result = self.knowledge_base.ingest_file(file_path)
            
            if result['success']:
                console.print(Panel(
                    f"✓ File ingested successfully\n"
                    f"Document ID: {result['doc_id']}\n"
                    f"Chunks: {result['chunks']}\n"
                    f"Characters: {result['characters']}",
                    title="Ingestion Result",
                    border_style="green"
                ))
            else:
                console.print(f"[red]Error: {result.get('error')}[/red]")
        
        except Exception as e:
            console.print(f"[red]Error ingesting file: {e}[/red]")
    
    def search_knowledge_base(self, query: str):
        """Search the knowledge base."""
        try:
            console.print(f"[yellow]Searching for: {query}[/yellow]")
            
            results = self.knowledge_base.search(query, top_k=3)
            
            if results:
                console.print(Panel(
                    f"Found {len(results)} results",
                    title="Search Results",
                    border_style="blue"
                ))
                
                for i, result in enumerate(results, 1):
                    text = result['text'][:200] + "..." if len(result['text']) > 200 else result['text']
                    score = result['score']
                    
                    console.print(f"\n[bold]Result {i}[/bold] (score: {score:.3f})")
                    console.print(text)
                    console.print()
            else:
                console.print("[yellow]No results found[/yellow]")
        
        except Exception as e:
            console.print(f"[red]Error searching: {e}[/red]")
    
    def show_stats(self):
        """Show system statistics."""
        try:
            stats = self.knowledge_base.get_stats()
            
            console.print(Panel(
                f"Total vectors: {stats['total_vectors']}\n"
                f"Dimension: {stats['dimension']}\n"
                f"Index type: {stats['index_type']}\n"
                f"Metadata count: {stats['metadata_count']}",
                title="Knowledge Base Statistics",
                border_style="cyan"
            ))
        
        except Exception as e:
            console.print(f"[red]Error getting stats: {e}[/red]")
    
    def process_query(self, query: str):
        """Process a user query."""
        try:
            console.print("[yellow]Processing...[/yellow]")
            
            # Execute query
            context = {'history': self.conversation_history}
            result = self.orchestrator.execute(query, context)
            
            # Add to history
            self.conversation_history.append({
                'query': query,
                'result': result
            })
            
            # Display result
            if result.get('success'):
                intent = result.get('intent', 'unknown')
                model = result.get('model', 'unknown')
                
                console.print(f"\n[dim]Intent: {intent} | Model: {model}[/dim]\n")
                
                # Format result based on type
                result_data = result.get('result')
                
                if isinstance(result_data, str):
                    console.print(Panel(result_data, border_style="green"))
                elif isinstance(result_data, dict):
                    # Pretty print dict
                    import json
                    console.print(Panel(
                        json.dumps(result_data, indent=2),
                        border_style="green"
                    ))
                elif isinstance(result_data, list):
                    for item in result_data:
                        console.print(f"• {item}")
                else:
                    console.print(Panel(str(result_data), border_style="green"))
            else:
                error = result.get('error', 'Unknown error')
                console.print(f"[red]Error: {error}[/red]")
        
        except Exception as e:
            console.print(f"[red]Error processing query: {e}[/red]")
    
    def run(self):
        """Run the interactive console."""
        # Print welcome message
        console.print(Panel(
            "[bold cyan]Neuro-Symbolic AI System[/bold cyan]\n\n"
            "Type your questions or commands. Use /help for available commands.",
            title="Welcome",
            border_style="cyan"
        ))
        
        # Main loop
        while True:
            try:
                # Get user input
                user_input = Prompt.ask("\n[bold blue]You[/bold blue]").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith('/'):
                    if not self.handle_command(user_input):
                        break
                else:
                    # Process as query
                    self.process_query(user_input)
            
            except KeyboardInterrupt:
                console.print("\n[yellow]Use /exit to quit[/yellow]")
            except EOFError:
                break
            except Exception as e:
                console.print(f"[red]Unexpected error: {e}[/red]")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Neuro-Symbolic AI Interactive Console')
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml, use config_lowmem.yaml for low-memory systems)'
    )
    
    args = parser.parse_args()
    
    try:
        console_app = AIConsole(config_path=args.config)
        console_app.run()
    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
