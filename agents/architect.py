import os
import instructor
import google.generativeai as genai
from langchain_core.messages import AIMessage
from core.state import AgentState
from core.schema import ImplementationPlan

# We configure the native google-generativeai SDK and wrap it with instructor
# to enable strict Pydantic model extraction.
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Wrap the Gemini client with Instructor
# This gives us access to the 'response_model' parameter
client = instructor.from_gemini(
    client=genai.GenerativeModel(
        model_name="models/gemini-3.6-flash",
    ),
    mode=instructor.Mode.GEMINI_JSON,
)

def architect_node(state: AgentState) -> dict:
    """
    The Architect node analyzes the user query and generates a structured plan.
    It returns a dictionary that LangGraph uses to update the global state.
    """
    user_query = state.get("user_query", "")
    messages = state.get("messages", [])
    
    # Format previous conversation context if it exists
    chat_history = "\n".join(
        f"{msg.type}: {msg.content}" for msg in messages[-5:] # Keep last 5 messages for context
    )
    
    # We explicitly tell the Architect what its job is and what to avoid.
    system_prompt = f"""
    You are the Architect Agent in a multi-agent coding system.
    Your job is to analyze the user's request and create a precise, step-by-step implementation plan.
    You do NOT write the final code. You break the problem down into actions (read_file, write_file, run_bash).
    
    User Query: {user_query}
    
    Recent Chat History:
    {chat_history}
    
    Think carefully about the architecture. If files need to be read first before writing, 
    include 'read_file' steps.
    """
    
    try:
        # Instructor forces the LLM to return data matching ImplementationPlan
        plan: ImplementationPlan = client.chat.completions.create(
            messages=[
                {"role": "user", "content": system_prompt}
            ],
            response_model=ImplementationPlan,
        )
        
        # Convert the Pydantic model to a dictionary to store in the LangGraph state
        plan_dict = plan.model_dump()
        
        # Create a summary message to append to the chat history
        summary = f"Architect generated a plan with {len(plan.steps)} steps.\nThought Process: {plan.thought_process}"
        
        # Return the state updates. LangGraph will merge this with the existing state.
        return {
            "current_plan": plan_dict,
            "messages": [AIMessage(content=summary)],
            "error": None # Clear any previous errors
        }
        
    except Exception as e:
        error_msg = f"Architect failed to generate plan: {str(e)}"
        return {
            "error": error_msg,
            "messages": [AIMessage(content=error_msg)]
        }