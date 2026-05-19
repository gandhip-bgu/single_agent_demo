const steps = [
  {
    focus: "Imports",
    title: "Imports before building the agent",
    explain:
      "These are the imports worth knowing when you build a single-agent demo: environment config, Pydantic validation, message history, tool definitions, the NVIDIA model wrapper, and the ReAct agent builder.",
    code: `import os
from dotenv import load_dotenv

from pydantic import BaseModel, ConfigDict, Field
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool, tool

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.prebuilt import create_react_agent`,
    lineNotes: {
      1: "os reads environment variables such as NVIDIA_MODEL and NVIDIA_MAX_TOKENS.",
      2: "load_dotenv loads the local .env file so secrets stay on the backend.",
      4: "Pydantic validates what data is allowed into the API and tool.",
      5: "HumanMessage and AIMessage let the backend keep short conversation history.",
      6: "tool is the simple decorator; StructuredTool and BaseTool are other tool-building styles.",
      8: "ChatNVIDIA is the LangChain wrapper around NVIDIA-hosted models.",
      9: "create_react_agent creates a prebuilt ReAct loop: model, tool call, observation, answer.",
    },
  },
  {
    focus: "Config",
    title: "Config is the safety boundary",
    explain:
      "Configuration is required. The API key, model name, and token limit live on the backend. The browser can use the demo, but it never receives the NVIDIA key.",
    code: `load_dotenv(".env")

model_name = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-super-120b-a12b")
max_tokens = int(os.getenv("NVIDIA_MAX_TOKENS", "2500"))
server_has_key = bool(os.getenv("NVIDIA_API_KEY"))`,
    lineNotes: {
      1: "This loads .env locally. Do not put the key in JavaScript or HTML.",
      3: "The model name is configurable without editing code.",
      4: "The output length is configurable. This is why longer code explanations are possible.",
      5: "The app can check whether the server has a key without exposing the key itself.",
    },
  },
  {
    focus: "Prompt",
    title: "The prompt is the agent's job description",
    explain:
      "The prompt defines behavior, not execution. It tells the model what role it has and when it should call the tool.",
    code: `SYSTEM_PROMPT = """You are RoboBuddy, a kind robot for children.

For every user message:
1. Compose the answer you want the child to hear.
2. Call the text_to_speech tool with exactly that answer.
3. Return the same answer text to the page.
"""`,
    lineNotes: {
      1: "This gives the agent its role and tone.",
      3: "This starts the rule set for each request.",
      4: "First the model decides the answer.",
      5: "Then the agent must call the only tool.",
      6: "Finally it returns the same answer so text and voice match.",
    },
  },
  {
    focus: "Pydantic",
    title: "Pydantic controls what reaches the agent",
    explain:
      "This is the first validation gate. The incoming request must have exactly the allowed fields. Bad shape, empty text, and overlong text are rejected before the agent sees them.",
    code: `class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=1500)
    session_id: str | None = None

async def chat(req: ChatRequest):
    message = req.message.strip()`,
    lineNotes: {
      1: "This class defines the allowed request shape.",
      2: "extra='forbid' means unknown fields are rejected, not silently accepted.",
      4: "message must be a string between 1 and 1500 characters.",
      5: "session_id is optional; the server can create one if it is missing.",
      7: "FastAPI automatically validates the body using ChatRequest.",
      8: "Only validated request data reaches this line.",
    },
  },
  {
    focus: "Tool Schema",
    title: "Pydantic controls what reaches the tool",
    explain:
      "This is the second validation gate. The tool accepts only one thing: final answer text. The agent cannot pass a filename, shell command, URL, payment amount, or hidden option because those fields are not in the schema.",
    code: `class TextToSpeechInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="The final answer to speak. Only text is accepted.",
    )

@tool(args_schema=TextToSpeechInput)
def text_to_speech(text: str) -> str:
    return make_audio_file_from(text)`,
    lineNotes: {
      1: "This schema is the contract for the tool.",
      2: "Unknown tool arguments are forbidden.",
      4: "The only allowed input field is text.",
      6: "The text cannot be empty.",
      7: "The text has a maximum length.",
      8: "The description tells the model how to use the argument.",
      11: "The tool decorator attaches the schema to the callable tool.",
      12: "The Python function receives only validated text.",
      13: "The tool performs the action: make an audio file from text.",
    },
  },
  {
    focus: "Tool Styles",
    title: "Different ways to create tools",
    explain:
      "A tool is a named action the agent may call. For this demo, the decorator style is cleanest. For larger systems, structured or class-based tools make validation and state management more explicit.",
    code: `# Style 1: decorator, best for small demos
@tool(args_schema=TextToSpeechInput)
def text_to_speech(text: str) -> str:
    return make_audio_file_from(text)

# Style 2: structured function wrapper
tts_tool = StructuredTool.from_function(
    func=text_to_speech_function,
    name="text_to_speech",
    description="Speak the final answer.",
    args_schema=TextToSpeechInput,
)

# Style 3: class-based tool for complex tools
class TextToSpeechTool(BaseTool):
    name = "text_to_speech"
    args_schema = TextToSpeechInput`,
    lineNotes: {
      1: "Decorator tools are easiest to teach and read.",
      2: "The schema says what the agent may pass into the tool.",
      3: "The function name becomes the tool identity unless overridden.",
      4: "The body is the real-world action.",
      6: "StructuredTool is useful when wrapping existing functions.",
      7: "This creates a tool object from a normal Python function.",
      9: "The name is what the agent sees.",
      10: "The description helps the model choose the tool correctly.",
      11: "The same Pydantic schema still protects the tool input.",
      14: "Class-based tools are better when the tool needs state or custom behavior.",
      17: "The class also declares the same schema boundary.",
    },
  },
  {
    focus: "Agent",
    title: "Create one ReAct agent",
    explain:
      "This is the single-agent system. The model is the reasoning engine, the prompt is the behavior policy, and the tools list is the action surface. Here the action surface has exactly one tool.",
    code: `llm = ChatNVIDIA(
    model=model_name,
    temperature=0.4,
    max_tokens=max_tokens,
)

agent = create_react_agent(
    model=llm,
    tools=[text_to_speech],
    prompt=SYSTEM_PROMPT,
)`,
    lineNotes: {
      1: "This creates the model client.",
      2: "The model comes from backend config.",
      3: "Temperature controls how creative the model is.",
      4: "max_tokens controls how long the answer can be.",
      7: "This creates the ReAct agent loop.",
      8: "The agent uses this model to reason.",
      9: "This list is the agent's allowed action surface. One tool means one possible action.",
      10: "The prompt gives the agent its operating instructions.",
    },
  },
  {
    focus: "Agent Styles",
    title: "Different ways to create agents",
    explain:
      "A prebuilt ReAct agent is the right teaching choice here. But it helps to show that agents can also be custom graphs or even tiny manual loops, depending on how much control you need.",
    code: `# Style 1: prebuilt ReAct agent
agent = create_react_agent(model=llm, tools=[text_to_speech])

# Style 2: custom graph when you want exact control
graph = StateGraph(MyState)
graph.add_node("agent", call_model)
graph.add_node("tool", call_tool)

# Style 3: ordinary code loop for very small demos
reply = llm.invoke(user_message)
audio = text_to_speech.invoke({"text": reply.content})`,
    lineNotes: {
      1: "Prebuilt ReAct is best for a clean classroom demo.",
      2: "The agent decides when to call the tool.",
      4: "Custom graphs are useful when every transition must be controlled.",
      5: "StateGraph lets you define the state machine yourself.",
      6: "One node can call the model.",
      7: "Another node can call the tool.",
      9: "A manual loop is not very agentic, but it is easy to understand.",
      10: "Call the model.",
      11: "Call the tool yourself.",
    },
  },
];

const stepRail = document.querySelector("#stepRail");
const counter = document.querySelector("#counter");
const focusLabel = document.querySelector("#focusLabel");
const stepTitle = document.querySelector("#stepTitle");
const stepExplain = document.querySelector("#stepExplain");
const codeBlock = document.querySelector("#codeBlock");
const lineNote = document.querySelector("#lineNote");
const backButton = document.querySelector("#backButton");
const nextButton = document.querySelector("#nextButton");

let currentStep = 0;
let currentLine = 1;

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function lineCount(step) {
  return step.code.split("\n").length;
}

function nearestLine(step, requestedLine) {
  return Math.max(1, Math.min(requestedLine, lineCount(step)));
}

function renderCode(step) {
  return step.code
    .split("\n")
    .map((line, index) => {
      const lineNumber = index + 1;
      const classes = ["code-line"];
      if (lineNumber === currentLine) classes.push("active-line");
      if (step.lineNotes[lineNumber]) classes.push("noted-line");

      return `<button class="${classes.join(" ")}" type="button" data-line="${lineNumber}">
        <span class="line-no">${lineNumber}</span>
        <span class="line-text">${escapeHtml(line) || " "}</span>
      </button>`;
    })
    .join("");
}

function renderRail() {
  stepRail.innerHTML = steps
    .map(
      (step, index) =>
        `<button class="step-button" type="button" data-step="${index}">
          ${String(index + 1).padStart(2, "0")} - ${step.focus}
        </button>`
    )
    .join("");
}

function updateLineNote() {
  const step = steps[currentStep];
  lineNote.textContent =
    step.lineNotes[currentLine] || "This line is supporting context.";
}

function renderStep(index, requestedLine = 1) {
  currentStep = Math.max(0, Math.min(index, steps.length - 1));
  const step = steps[currentStep];
  currentLine = nearestLine(step, requestedLine);

  counter.textContent = `Step ${currentStep + 1} of ${steps.length}`;
  focusLabel.textContent = `${step.focus} - line ${currentLine}`;
  stepTitle.textContent = step.title;
  stepExplain.textContent = step.explain;
  codeBlock.innerHTML = renderCode(step);
  updateLineNote();

  document.querySelectorAll(".step-button").forEach((button) => {
    button.classList.toggle(
      "active",
      Number(button.dataset.step) === currentStep
    );
  });

  backButton.disabled = currentStep === 0 && currentLine === 1;
  nextButton.textContent =
    currentStep === steps.length - 1 && currentLine === lineCount(step)
      ? "Show Render"
      : "Next Line";
}

function nextLine() {
  const step = steps[currentStep];
  if (currentLine < lineCount(step)) {
    renderStep(currentStep, currentLine + 1);
    return;
  }
  if (currentStep === steps.length - 1) {
    window.location.href = "/";
    return;
  }
  renderStep(currentStep + 1, 1);
}

function previousLine() {
  if (currentLine > 1) {
    renderStep(currentStep, currentLine - 1);
    return;
  }
  if (currentStep > 0) {
    renderStep(currentStep - 1, lineCount(steps[currentStep - 1]));
  }
}

stepRail.addEventListener("click", (event) => {
  const button = event.target.closest("[data-step]");
  if (!button) return;
  renderStep(Number(button.dataset.step), 1);
});

codeBlock.addEventListener("click", (event) => {
  const line = event.target.closest("[data-line]");
  if (!line) return;
  renderStep(currentStep, Number(line.dataset.line));
});

nextButton.addEventListener("click", nextLine);
backButton.addEventListener("click", previousLine);

document.addEventListener("keydown", (event) => {
  const key = event.key.toLowerCase();
  if (["enter", " ", "arrowright", "d"].includes(key)) {
    event.preventDefault();
    nextLine();
  }
  if (["arrowleft", "a"].includes(key)) {
    event.preventDefault();
    previousLine();
  }
  if (key === "r") {
    window.location.href = "/";
  }
});

renderRail();
renderStep(0, 1);
