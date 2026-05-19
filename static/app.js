const form = document.querySelector("#agentForm");
const input = document.querySelector("#messageInput");
const statusEl = document.querySelector("#status");
const audio = document.querySelector("#audio");
const trace = document.querySelector("#trace");
const responseOutput = document.querySelector("#responseOutput");
const lastCommand = document.querySelector("#lastCommand");
const toolBadge = document.querySelector("#toolBadge");

let sessionId = localStorage.getItem("robobuddy_session_id");

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    statusEl.textContent = data.nvidia_key_present
      ? `Backend ready: ${data.model}`
      : "Backend ready, but NVIDIA_API_KEY is not set";
    statusEl.classList.toggle("warn", !data.nvidia_key_present && !data.allow_mock_agent);
  } catch (err) {
    statusEl.textContent = "Backend is not reachable";
    statusEl.classList.add("warn");
  }
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderMarkdownLite(text) {
  const parts = text.split(/```/g);
  return parts
    .map((part, index) => {
      if (index % 2 === 1) {
        const cleaned = part.replace(/^[a-zA-Z0-9_-]+\n/, "");
        return `<pre class="code-block"><code>${escapeHtml(cleaned.trim())}</code></pre>`;
      }

      const escaped = escapeHtml(part.trim());
      return escaped
        .split(/\n{2,}/)
        .filter(Boolean)
        .map((paragraph) => {
          const liney = paragraph
            .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
            .replace(/`([^`]+)`/g, "<code>$1</code>")
            .replace(/\n/g, "<br />");
          return `<p>${liney}</p>`;
        })
        .join("");
    })
    .join("");
}

function setBusy(isBusy) {
  input.disabled = isBusy;
  form.querySelector("button").disabled = isBusy;
  toolBadge.textContent = isBusy ? "Agent thinking..." : "Tool ready";
  toolBadge.classList.toggle("working", isBusy);
}

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;

  input.value = "";
  lastCommand.textContent = `Last command: ${text}`;
  responseOutput.innerHTML = "<p>RoboBuddy is thinking, then using its voice tool...</p>";
  setBusy(true);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Something went wrong.");
    }

    sessionId = data.session_id;
    localStorage.setItem("robobuddy_session_id", sessionId);

    responseOutput.innerHTML = renderMarkdownLite(data.reply);
    trace.textContent = JSON.stringify(data.trace, null, 2);
    toolBadge.textContent = data.tool_used ? "TTS tool used" : "TTS fallback used";

    if (data.audio_url) {
      audio.src = `${data.audio_url}?t=${Date.now()}`;
      audio.play().catch(() => {
        // Browsers sometimes block autoplay. The controls are visible.
      });
    }
  } catch (err) {
    responseOutput.innerHTML = `<p><strong>Oops:</strong> ${escapeHtml(err.message)}</p>`;
    toolBadge.textContent = "Error";
  } finally {
    setBusy(false);
    input.focus();
  }
});

checkHealth();
