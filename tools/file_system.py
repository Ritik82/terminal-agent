import os
from langchain_core.tools import tool

@tool
def list_directory(directory_path: str = ".") -> str:
    """
    Lists all files and directories in the specified path. 
    Use this to explore the project structure before reading specific files.
    """
    try:
        items = os.listdir(directory_path)
        # Filter out common noisy directories like .git or __pycache__
        filtered_items = [
            item for item in items 
            if item not in [".git", "__pycache__", "venv", "node_modules"]
        ]
        
        if not filtered_items:
            return f"Directory '{directory_path}' is empty or contains only ignored folders."
            
        return f"Contents of {directory_path}:\n" + "\n".join(filtered_items)
    except FileNotFoundError:
        return f"Error: Directory '{directory_path}' not found."
    except Exception as e:
        return f"Error listing directory: {str(e)}"

@tool
def read_file(filepath: str) -> str:
    """
    Reads and returns the exact contents of a local file.
    Always use this to inspect existing code before making changes.
    """
    try:
        if not os.path.exists(filepath):
            return f"Error: File '{filepath}' does not exist."
            
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Add line numbers to help the LLM navigate the file (optional but helpful)
        lines = content.split('\n')
        numbered_lines = [f"{i+1:4d} | {line}" for i, line in enumerate(lines)]
        return "\n".join(numbered_lines)
        
    except Exception as e:
        return f"Error reading file '{filepath}': {str(e)}"

@tool
def write_file(filepath: str, content: str) -> str:
    """
    Writes content to a file, overwriting it completely if it exists.
    Creates the file and any necessary parent directories if they don't exist.
    """
    try:
        # Ensure parent directories exist
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
            
        return f"Successfully wrote to {filepath}"
    except Exception as e:
        return f"Error writing to file '{filepath}': {str(e)}"