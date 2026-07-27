import os
import sys
from dotenv import load_dotenv

# 1. LOAD ENVIRONMENT VARIABLES FIRST!
# This must happen before we import our agents, because the agents 
# initialize the Gemini LLM at the module level.
load_dotenv()

if not os.environ.get("GEMINI_API_KEY"):
    print("Error: GEMINI_API_KEY is missing. Please add it to your .env file.")
    sys.exit(1)

# Alias the key just in case LangChain expects the standard GOOGLE_API_KEY variable internally
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ.get("GEMINI_API_KEY")

# 2. NOW WE CAN SAFELY IMPORT EVERYTHING ELSE
# Terminal UI libraries
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from prompt_toolkit import PromptSession
from prompt_toolkit.styles import Style

# LangGraph and LangChain basics
from typing import Literal
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

# Local imports
from core.state import AgentState
from agents.architect import architect_node
from agents.coder import coder_node
from tools.file_system import read_file, write_file
from tools.shell import run_bash_command


# Initialize Rich console for beautiful output
console = Console()

def build_graph() -> StateGraph:
    """
    Constructs the LangGraph state machine routing logic.
    """
    # 1. Initialize the graph with our custom state dictionary
    workflow = StateGraph(AgentState)
    
    # 2. Add the nodes (the agents and tools)
    workflow.add_node("architect", architect_node)
    workflow.add_node("coder", coder_node)
    
    # ToolNode automatically runs the tools requested by the LLM's ToolCalls
    tools = [read_file, write_file, run_bash_command]
    workflow.add_node("tools", ToolNode(tools))
    
    # 3. Define the routing logic (Edges)
    workflow.add_edge(START, "architect")
    workflow.add_edge("architect", "coder")
    
    # Conditional routing for the Coder
    def router(state: AgentState) -> Literal["tools", "__end__"]:
        messages = state.get("messages", [])
        last_message = messages[-1]
        
        # Safety catch: prevent infinite ReAct loops
        if state.get("loop_count", 0) > 15:
            console.print("[bold red]Max tool execution loop reached. Halting.[/bold red]")
            return "__end__"
            
        # If the LLM returned a tool_call, route to the 'tools' node
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
            
        # If no tool calls, it means the Coder is finished with the plan
        return "__end__"
        
    workflow.add_conditional_edges("coder", router)
    
    # After tools finish executing, always route back to the Coder to evaluate the results
    workflow.add_edge("tools", "coder")
    
    # Compile the graph into an executable application
    return workflow.compile()

def run_cli():
    """
    Runs the interactive terminal loop using Prompt Toolkit and Rich.
    """
    app = build_graph()
    
    # Custom styling for the input prompt
    style = Style.from_dict({
        'prompt': 'ansicyan bold',
    })
    session = PromptSession(style=style)
    
    console.print(Panel.fit(
        "[bold magenta]Multi-Agent Terminal Assistant[/bold magenta]\n"
        "Powered by LangGraph & Gemini 2.5 Flash\n"
        "Type 'exit' or 'quit' to close.",
        border_style="magenta"
    ))
    
    # We maintain the message history across the session here
    chat_history = []
    
    while True:
        try:
            # Get user input
            user_input = session.prompt("\n🚀 You: ")
            
            if user_input.lower() in ['exit', 'quit']:
                console.print("[bold yellow]Goodbye![/bold yellow]")
                break
            if not user_input.strip():
                continue
                
            # Append human message to history
            human_msg = HumanMessage(content=user_input)
            chat_history.append(human_msg)
            
            # Prepare the state for this run
            initial_state = {
                "user_query": user_input,
                "messages": chat_history,
                "loop_count": 0,
                "error": None
            }
            
            console.print("\n[bold dim]Executing...[/bold dim]")
            
            # Stream the execution events from the graph
            for event in app.stream(initial_state):
                for node_name, node_state in event.items():
                    # Handle Architect output
                    if node_name == "architect":
                        if node_state.get("error"):
                            console.print(f"[bold red]{node_state['error']}[/bold red]")
                            break
                        console.print(Panel(
                            f"[bold cyan]Architect Plan:[/bold cyan]\n"
                            f"Total Steps: {len(node_state['current_plan']['steps'])}\n"
                            f"[dim italic]Thinking: {node_state['current_plan']['thought_process']}[/dim italic]",
                            border_style="cyan"
                        ))
                        
                    # Handle Coder output
                    elif node_name == "coder":
                        last_msg = node_state["messages"][-1]
                        
                        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                            for tc in last_msg.tool_calls:
                                tool_name = tc.get("name")
                                tool_args = tc.get("args")
                                console.print(f"[yellow]⚙️ Coder called {tool_name}:[/yellow] {tool_args}")
                        elif last_msg.content:
                            # Handle Gemini occasionally returning a list instead of a raw string
                            content_str = last_msg.content
                            if isinstance(content_str, list):
                                content_str = "".join([
                                    item.get("text", "") if isinstance(item, dict) else str(item) 
                                    for item in content_str
                                ])
                                
                            console.print(Panel(
                                Markdown(content_str), 
                                title="Coder Final Response", 
                                border_style="green"
                            ))
                            # Save the final text response back to our persistent history
                            chat_history.append(last_msg)
                            
                    # Handle Tool Node output
                    elif node_name == "tools":
                        last_msg = node_state["messages"][-1]
                        # Truncate terminal output if it's massive to avoid flooding the UI
                        content = last_msg.content
                        display_content = content if len(content) < 300 else content[:300] + "\n...[truncated for display]"
                        console.print(f"[dim]🔧 Tool Result:\n{display_content}[/dim]")
                        
        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            console.print("\n[bold yellow]Execution interrupted by user.[/bold yellow]")
            continue
        except Exception as e:
            console.print(f"[bold red]Unexpected Error: {str(e)}[/bold red]")

if __name__ == "__main__":
    run_cli()