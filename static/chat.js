const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const formError = document.querySelector("#form-error");
const statusDot = document.querySelector("#status-dot");
const statusText = document.querySelector("#status-text");

let isSending = false;

function scrollToLatest() {
  messages.scrollTo({ top: messages.scrollHeight, behavior: "smooth" });
}

function setStatus(ready, label) {
  statusText.textContent = label;
  statusDot.className = `h-1.5 w-1.5 rounded-full ${
    ready ? "bg-emerald-400" : "bg-amber-400"
  }`;
}

function makeMessage(role, text, sources = [], isError = false) {
  const row = document.createElement("article");
  row.className = `message-row ${role}${isError ? " message-error" : ""} message-in`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "assistant" ? "✦" : "Y";

  const content = document.createElement("div");
  content.className = "message-content";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const name = document.createElement("span");
  name.textContent = role === "assistant" ? "Orbit" : "You";
  const time = document.createElement("time");
  time.dateTime = new Date().toISOString();
  time.textContent = new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date());
  meta.append(name, time);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  content.append(meta, bubble);

  if (sources.length > 0) {
    const sourceList = document.createElement("div");
    sourceList.className = "source-list";
    const label = document.createElement("span");
    label.className = "source-heading";
    label.textContent = "SOURCES";
    sourceList.append(label);
    for (const source of sources) {
      const badge = document.createElement("span");
      badge.className = "source-badge";
      badge.textContent = `${source.source} · ${source.location}`;
      sourceList.append(badge);
    }
    content.append(sourceList);
  }

  if (role === "user") {
    row.append(content, avatar);
  } else {
    row.append(avatar, content);
  }
  messages.append(row);
  scrollToLatest();
  return row;
}

function makeTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row assistant message-in";
  row.setAttribute("aria-label", "Orbit is thinking");
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "✦";
  const indicator = document.createElement("div");
  indicator.className = "typing-indicator";
  indicator.innerHTML = '<span></span><span></span><span></span>';
  row.append(avatar, indicator);
  messages.append(row);
  scrollToLatest();
  return row;
}

async function sendMessage(message) {
  if (isSending || !message.trim()) return;
  isSending = true;
  welcome.classList.add("hidden");
  formError.classList.add("hidden");
  makeMessage("user", message.trim());
  input.value = "";
  input.style.height = "auto";
  input.disabled = true;
  sendButton.disabled = true;
  const typing = makeTypingIndicator();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: message.trim() }),
    });
    const payload = await response.json();
    typing.remove();

    if (!response.ok) {
      throw new Error(payload.error || "The chat service could not answer. Try again.");
    }
    makeMessage("assistant", payload.answer, payload.sources || []);
  } catch (error) {
    typing.remove();
    makeMessage(
      "assistant",
      error instanceof TypeError
        ? "I couldn't connect to the chat service. Please check that the server is running and try again."
        : error.message,
      [],
      true,
    );
  } finally {
    isSending = false;
    input.disabled = false;
    sendButton.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!input.value.trim()) {
    formError.textContent = "Type a question to get started.";
    formError.classList.remove("hidden");
    input.focus();
    return;
  }
  sendMessage(input.value);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 128)}px`;
  formError.classList.add("hidden");
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    if (isSending) return;
    const prompt = button.dataset.prompt;
    input.value = prompt;
    sendMessage(prompt);
  });
});

document.querySelectorAll("#new-chat, #new-chat-mobile").forEach((button) => {
  button.addEventListener("click", () => {
    if (isSending) return;
    messages.querySelectorAll(".message-row").forEach((message) => message.remove());
    welcome.classList.remove("hidden");
    formError.classList.add("hidden");
    input.value = "";
    input.style.height = "auto";
    input.focus();
  });
});

fetch("/api/status")
  .then(async (response) => {
    const status = await response.json();
    if (!response.ok || !status.ready) {
      setStatus(false, "Knowledge base unavailable");
      return;
    }
    setStatus(true, `${status.chunks} knowledge passages ready`);
  })
  .catch(() => setStatus(false, "Chat service unavailable"));
