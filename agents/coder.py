import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, AIMessage,HumanMessage
from core.state import AgentState
from tools.file_system import read_file, write_file
from tools.shell import run_bash_command

# We use ChatGoogleGenerativeAI from LangChain to natively support tool calling
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2, # Low temperature for more deterministic, predictable coding
    api_key=os.environ.get("GEMINI_API_KEY")
)

# Bind the tools to the LLM so it knows what functions it can call
tools = [read_file, write_file, run_bash_command]
llm_with_tools = llm.bind_tools(tools)

def coder_node(state: AgentState) -> dict:
    """
    The Coder node reads the Architect's plan and executes it by calling tools.
    If it needs to write code, run tests, or read files, it issues ToolCalls.
    """
    plan_dict = state.get("current_plan")
    messages = state.get("messages", [])
    
    # If there's no plan, something went wrong in the routing. Just return an error.
    if not plan_dict:
        return {"error": "Coder received no plan from the Architect."}
        
    # Format the Pydantic dictionary plan into a readable string for the Coder's system prompt
    steps = plan_dict.get("steps", [])
    formatted_steps = "\n".join(
        f"{i+1}. [{step.get('action_type')}] {step.get('description')} (Target: {step.get('target_file')})"
        for i, step in enumerate(steps)
    )
    
    system_prompt = f"""
    You are the Coder Agent. Your job is to execute the Architect's plan step-by-step.
    You have access to tools to read files, write files, and run terminal commands.
    
    Here is the implementation plan:
    {formatted_steps}
    
    Instructions:
    1. Look at the plan and the recent conversation history (tool results).
    2. Decide the next logical step to take based on the plan.
    3. Call the appropriate tool (e.g., write_file to create/update code, run_bash_command to test).
    4. If a command fails, read the error output and try to fix it.
    5. If the plan is completely finished, output a final summary of what you did.
    6. ONLY focus on the plan. Do not get distracted.
    """
    
    # Prepend the system message to the current conversation history.
    # We don't save the system message to state, just use it for this specific LLM call.
    messages_for_llm = [SystemMessage(content=system_prompt)] + messages + [HumanMessage(content="Please start executing the plan now.")]
    
    try:
        # Invoke the LLM. It will return either an AIMessage with text (if finished) 
        # or an AIMessage with tool_calls (if it wants to execute a tool).
        response = llm_with_tools.invoke(messages_for_llm)
        
        # Track loop count to prevent infinite tool-calling loops
        current_loop = state.get("loop_count", 0) + 1
        
        return {
            "messages": [response],
            "loop_count": current_loop,
            "error": None
        }
        
    except Exception as e:
        error_msg = f"Coder failed to execute: {str(e)}"
        return {
            "error": error_msg,
            "messages": [AIMessage(content=error_msg)]
        }