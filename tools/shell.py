import subprocess
from langchain_core.tools import tool

@tool
def run_bash_command(command: str) -> str:
    """
    Executes a bash command in the terminal and returns the combined stdout and stderr.
    Use this to run tests (e.g., 'pytest'), build steps, or git commands.
    Wait for the command to finish before proceeding.
    """
    try:
        # Run the command with a timeout to prevent hanging the agent
        # capture_output=True grabs both stdout and stderr
        # text=True returns strings instead of bytes
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30 
        )
        
        # Combine output logic for the LLM context
        output = []
        if result.stdout:
            output.append(f"--- STDOUT ---\n{result.stdout.strip()}")
        if result.stderr:
            output.append(f"--- STDERR ---\n{result.stderr.strip()}")
            
        if not output:
            return f"Command '{command}' executed successfully with no output."
            
        # Include the exit code so the agent knows if a test failed
        exit_status = f"Exit Code: {result.returncode}"
        return f"{exit_status}\n" + "\n".join(output)
        
    except subprocess.TimeoutExpired:
        return f"Error: Command '{command}' timed out after 30 seconds."
    except Exception as e:
        return f"Error executing command '{command}': {str(e)}"
