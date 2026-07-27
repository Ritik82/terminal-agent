# Terminal Agent

A multi-agent coding assistant built with Python, LangGraph, and Gemini that can plan and execute software tasks through an interactive terminal interface.

## Overview

This project implements a lightweight agentic workflow where two specialized agents collaborate:

- an Architect agent that turns a user request into a structured implementation plan
- a Coder agent that executes the plan by reading files, writing files, and running shell commands

The system is orchestrated with LangGraph and uses Gemini models through LangChain and Instructor for structured planning.

## Features

- Interactive terminal UI with Rich formatting
- Multi-agent workflow with planning and execution stages
- Structured task planning using Pydantic schemas
- Tool-augmented coding loop for file and shell operations
- Loop protection to avoid endless tool-calling cycles
- Environment-based configuration with Gemini API support

## Architecture

### High-level flow

```mermaid
flowchart TD
    A[User] --> B[CLI Prompt Interface]
    B --> C[Architect Agent]
    C --> D[Implementation Plan]
    D --> E[Coder Agent]
    E --> F[Tool Node]
    F --> G[File System Tools]
    F --> H[Shell Tools]
    G --> E
    H --> E
    E --> I[Final Response]
    I --> B
```

### Component map

```mermaid
flowchart LR
    subgraph App
        main[main.py]
        state[core/state.py]
        schema[core/schema.py]
        architect[agents/architect.py]
        coder[agents/coder.py]
        fs[tools/file_system.py]
        shell[tools/shell.py]
    end

    main --> architect
    main --> coder
    main --> state
    main --> schema
    architect --> schema
    architect --> state
    coder --> state
    coder --> fs
    coder --> shell
```

## Project Structure

```text
agents/
  architect.py       # Generates an implementation plan
  coder.py           # Executes the plan with tool calling
core/
  schema.py          # Pydantic models for structured plans
  state.py           # LangGraph state definition
tools/
  file_system.py     # Read/write/list file tools
  shell.py           # Shell command execution tool
main.py              # Entry point and graph orchestration
requirements.txt    # Python dependencies
```

## How It Works

1. The user enters a request in the terminal UI.
2. The Architect agent analyzes the request and produces a step-by-step plan.
3. The Coder agent receives the plan and decides whether it needs to read files, write files, or run commands.
4. Tool calls are executed through the LangGraph tool node.
5. Results are fed back into the Coder, which continues until it produces a final response.

## Main Modules

### main.py
The entry point for the application. It loads environment variables, builds the LangGraph workflow, and runs the interactive terminal loop.

### agents/architect.py
Responsible for planning. It uses Gemini via Instructor to create a structured implementation plan with steps and metadata.

### agents/coder.py
Responsible for execution. It uses a Gemini model with tool binding to perform actions such as reading files, writing files, and running shell commands.

### tools/file_system.py
Exposes tools for listing directories, reading files, and writing files.

### tools/shell.py
Exposes a shell execution tool for running terminal commands with timeout handling.

## Setup

1. Create and activate a virtual environment

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

   On Windows PowerShell:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Configure the API key

   Create a .env file in the project root with:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage

Run the application:

```bash
python main.py
```

Then enter tasks such as:

- create a new Python script
- update an existing file
- inspect the repository and explain it
- run tests or build commands

Type exit or quit to leave the interactive session.

## Dependencies

- LangGraph for orchestration
- LangChain Google GenAI for model integration
- Instructor for structured outputs
- Prompt Toolkit and Rich for the terminal interface
- Pydantic for schema validation

## Notes

- The current workflow uses one Coder agent with tool access.
- The graph includes loop protection to avoid infinite tool loops.
- The system is best suited for repository-aware coding tasks and terminal-driven development workflows.

## Possible Improvements

- add a reviewer or tester agent
- improve retry and error-recovery logic
- add safer confirmation prompts for destructive actions
- add persistent memory across sessions
