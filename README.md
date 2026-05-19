# RoboBuddy Single-Agent Demo

A local hands-on website for teaching children what a single-agent system does.
The backend creates one LangChain/LangGraph ReAct agent using NVIDIA's hosted
models. The agent has exactly one tool: `text_to_speech`, which converts the
agent's answer into a local WAV file that the browser can play.

The UI is a single command deck rather than a chat transcript, so it works well
with dictation tools such as Whispr Flow: speak text into the input, then press
Enter. Ask "How do I develop an agent like this?" to get a strategy and code
walkthrough.

## Architecture

```text
Browser UI
  -> FastAPI /api/chat
    -> LangChain/LangGraph ReAct agent
      -> ChatNVIDIA model
      -> one tool: text_to_speech
    -> response text + local audio URL
```

The NVIDIA API key is read only by the backend from `.env` or your shell
environment. It is never sent to the browser.

## Setup

```powershell
cd "C:\Users\user\Documents\BGU\Sem 6\Website\single_agent_robot_demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

In `.env`, set:

```text
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_MAX_TOKENS=2500
```

## Run

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## Quick UI Test Without NVIDIA

For testing the robot UI and text-to-speech without using the NVIDIA API, set:

```text
ALLOW_MOCK_AGENT=true
```

This mock mode is only for local smoke testing. The real demo uses
`ChatNVIDIA` and the ReAct agent.

## Teaching Script

Try explaining the flow like this:

1. The child types a message.
2. The website sends it to one backend agent.
3. The agent thinks of a friendly answer.
4. Before replying, the agent uses its only tool: text-to-speech.
5. The page shows the answer and plays the voice.

That is the key idea: an agent is not just a chatbot. It can choose and use
tools to act in the world.
