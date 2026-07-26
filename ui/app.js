const messagesEl = document.querySelector("#messages");
const chatForm = document.querySelector("#chatForm");
const messageInput = document.querySelector("#messageInput");
const sendButton = document.querySelector("#sendButton");
const statusText = document.querySelector("#statusText");
const sessionIdEl = document.querySelector("#sessionId");
const newChatButton = document.querySelector("#newChatButton");
const closeSessionButton = document.querySelector("#closeSessionButton");
const refreshSessionsButton = document.querySelector("#refreshSessionsButton");
const sessionsListEl = document.querySelector("#sessionsList");

const CURRENT_SESSION_KEY = "portfolio-agent-session-id";
const LEGACY_MESSAGES_KEY = "portfolio-agent-messages";
const SESSION_MESSAGES_KEY = "portfolio-agent-messages-by-session";

let sessionId = localStorage.getItem("portfolio-agent-session-id") || "";
let messagesBySession = JSON.parse(localStorage.getItem(SESSION_MESSAGES_KEY) || "{}");
let messages = sessionId
  ? messagesBySession[sessionId] || JSON.parse(localStorage.getItem(LEGACY_MESSAGES_KEY) || "[]")
  : [];
let activeSessions = [];
let busy = false;

async function readResponsePayload(response) {
  const text = await response.text();
  if (!text) {
    return {};
  }

  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

function saveLocalState() {
  if (sessionId) {
    messagesBySession[sessionId] = messages;
    localStorage.setItem(CURRENT_SESSION_KEY, sessionId);
  } else {
    localStorage.removeItem(CURRENT_SESSION_KEY);
  }
  localStorage.setItem(SESSION_MESSAGES_KEY, JSON.stringify(messagesBySession));
  localStorage.setItem(LEGACY_MESSAGES_KEY, JSON.stringify(messages));
}

function currentSessionLabel() {
  if (!sessionId) {
    return "New conversation";
  }

  const activeSession = activeSessions.find((session) => session.session_id === sessionId);
  return activeSession?.last_user_message || "Active conversation";
}

function messagesFromState(state) {
  return (state.messages || [])
    .map((message) => {
      if (message.type === "human") {
        return { role: "user", content: String(message.content || "") };
      }
      if (message.type === "ai" && String(message.content || "").trim()) {
        return {
          role: "assistant",
          content: String(message.content || ""),
          images: message.additional_kwargs?.images || [],
        };
      }
      return null;
    })
    .filter(Boolean);
}

function cleanModelText(value) {
  return String(value || "")
    .replace(/\r\n/g, "\n")
    .replace(/!\[[^\]]*]\([^)]*\)/g, "")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<\/?[^>]+>/g, "")
    .replace(/&nbsp;/gi, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function appendInlineMarkdown(parent, text) {
  const parts = String(text).split(/(\*\*[^*]+\*\*)/g);
  for (const part of parts) {
    if (!part) {
      continue;
    }

    if (part.startsWith("**") && part.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      parent.appendChild(strong);
    } else {
      parent.appendChild(document.createTextNode(part));
    }
  }
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cleanModelText(cell));
}

function splitCellItems(text) {
  return cleanModelText(text)
    .split(/\s*(?:\u2022|->)\s+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function isTableSeparator(line) {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
}

function renderParagraph(text) {
  const paragraph = document.createElement("p");
  appendInlineMarkdown(paragraph, text);
  return paragraph;
}

function renderList(lines) {
  const list = document.createElement("ul");
  list.className = "markdown-list";
  for (const line of lines) {
    const item = document.createElement("li");
    appendInlineMarkdown(item, line.replace(/^\s*(?:[-*]|\u2022)\s+/, ""));
    list.appendChild(item);
  }
  return list;
}

function renderAnswerCards(lines) {
  const headers = splitTableRow(lines[0]);
  const rows = lines.slice(2).map(splitTableRow).filter((row) => row.some(Boolean));
  const cards = document.createElement("div");
  cards.className = "answer-cards";

  for (const row of rows) {
    const card = document.createElement("section");
    card.className = "answer-card";

    const title = document.createElement("h4");
    appendInlineMarkdown(title, row[0] || "Details");
    card.appendChild(title);

    for (let index = 1; index < Math.max(headers.length, row.length); index += 1) {
      const value = row[index] || "";
      if (!value.trim()) {
        continue;
      }

      const field = document.createElement("div");
      field.className = "answer-card-field";

      const label = document.createElement("span");
      label.className = "answer-card-label";
      label.textContent = headers[index] || "Details";
      field.appendChild(label);

      const items = splitCellItems(value);
      if (items.length > 1) {
        field.appendChild(renderList(items.map((item) => `- ${item}`)));
      } else {
        field.appendChild(renderParagraph(value));
      }

      card.appendChild(field);
    }

    cards.appendChild(card);
  }

  return cards;
}

function renderMessageContent(text) {
  const container = document.createElement("div");
  container.className = "bubble-content";
  const lines = cleanModelText(text).split("\n");

  for (let index = 0; index < lines.length;) {
    const line = lines[index].trim();

    if (!line || /^-{3,}$/.test(line)) {
      index += 1;
      continue;
    }

    if (line.startsWith("|") && lines[index + 1] && isTableSeparator(lines[index + 1])) {
      const tableLines = [line, lines[index + 1]];
      index += 2;
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        tableLines.push(lines[index].trim());
        index += 1;
      }
      container.appendChild(renderAnswerCards(tableLines));
      continue;
    }

    if (/^#{1,4}\s+/.test(line)) {
      const level = Math.min(4, line.match(/^#+/)[0].length);
      const heading = document.createElement(`h${level}`);
      appendInlineMarkdown(heading, line.replace(/^#{1,4}\s+/, ""));
      container.appendChild(heading);
      index += 1;
      continue;
    }

    if (/^\s*(?:[-*]|\u2022)\s+/.test(line)) {
      const listLines = [];
      while (index < lines.length && /^\s*(?:[-*]|\u2022)\s+/.test(lines[index])) {
        listLines.push(lines[index]);
        index += 1;
      }
      container.appendChild(renderList(listLines));
      continue;
    }

    const paragraphLines = [line];
    index += 1;
    while (
      index < lines.length
      && lines[index].trim()
      && !/^-{3,}$/.test(lines[index].trim())
      && !/^#{1,4}\s+/.test(lines[index].trim())
      && !/^\s*(?:[-*]|\u2022)\s+/.test(lines[index])
      && !(lines[index].trim().startsWith("|") && lines[index + 1] && isTableSeparator(lines[index + 1]))
    ) {
      paragraphLines.push(lines[index].trim());
      index += 1;
    }
    container.appendChild(renderParagraph(paragraphLines.join(" ")));
  }

  return container;
}

function render() {
  sessionIdEl.textContent = currentSessionLabel();
  closeSessionButton.disabled = !sessionId || busy;
  sendButton.disabled = busy;
  refreshSessionsButton.disabled = busy;

  renderSessionsList();

  messagesEl.innerHTML = "";
  if (messages.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <h3>Start a portfolio conversation</h3>
      <p>Ask about compliance, risk exposure, holdings, policy violations, or what changed during this session.</p>
    `;
    messagesEl.appendChild(empty);
    return;
  }

  for (const message of messages) {
    const item = document.createElement("article");
    item.className = `message ${message.role}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = message.role === "user" ? "You" : "AI";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.appendChild(renderMessageContent(message.content));

    item.append(avatar, bubble);

    if (message.images?.length) {
      const imageList = document.createElement("div");
      imageList.className = "message-images";
      for (const image of message.images) {
        const figure = document.createElement("figure");
        figure.className = "chart-figure";

        const chart = document.createElement("img");
        chart.src = image.data_url;
        chart.alt = image.title || "Generated line chart";

        const caption = document.createElement("figcaption");
        caption.textContent = image.explanation || image.title || "Generated chart";

        figure.append(chart, caption);
        imageList.appendChild(figure);
      }
      item.appendChild(imageList);
    }

    messagesEl.appendChild(item);
  }

  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderSessionsList() {
  sessionsListEl.innerHTML = "";

  if (activeSessions.length === 0) {
    const empty = document.createElement("p");
    empty.className = "sessions-empty";
    empty.textContent = "No active sessions yet.";
    sessionsListEl.appendChild(empty);
    return;
  }

  for (const [index, session] of activeSessions.entries()) {
    const item = document.createElement("button");
    item.className = `session-item${session.session_id === sessionId ? " active" : ""}`;
    item.type = "button";
    item.disabled = busy;
    item.dataset.sessionId = session.session_id;

    const name = document.createElement("span");
    name.className = "session-name";
    name.textContent = `Conversation ${index + 1}`;

    const meta = document.createElement("span");
    meta.className = "session-meta";
    meta.textContent = session.last_user_message || `${session.message_count} messages`;

    item.append(name, meta);
    sessionsListEl.appendChild(item);
  }
}

function setBusy(nextBusy, label = "") {
  busy = nextBusy;
  statusText.textContent = label || "Ready to analyze your portfolio.";
  render();
}

function closeSessionMessage(payload) {
  const memory = payload.memory || {};
  if (memory.status === "saved") {
    return "Session closed. I saved the full conversation memory for future retrieval.";
  }
  if (memory.status === "skipped") {
    return `Session closed. Memory was not saved because ${memory.reason || "there was no transcript to save."}`;
  }
  if (memory.status === "failed") {
    return `Session closed, but memory was not saved: ${memory.message || memory.error || "memory persistence failed."}`;
  }
  return "Session closed.";
}

async function refreshSessions() {
  try {
    const response = await fetch("/sessions");
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load sessions.");
    }
    activeSessions = payload.sessions || [];

    if (sessionId && !activeSessions.some((session) => session.session_id === sessionId)) {
      sessionId = "";
      messages = [];
      saveLocalState();
    }

    render();
  } catch (error) {
    statusText.textContent = `Could not refresh sessions: ${error.message}`;
  }
}

async function loadSession(nextSessionId) {
  if (!nextSessionId || nextSessionId === sessionId || busy) {
    return;
  }

  setBusy(true, "Loading session...");
  try {
    const response = await fetch(`/sessions/${encodeURIComponent(nextSessionId)}`);
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load the selected session.");
    }

    sessionId = payload.session_id;
    messages = messagesFromState(payload.state || {});
    messagesBySession[sessionId] = messages;
    saveLocalState();
    setBusy(false, "Session loaded.");
    await refreshSessions();
  } catch (error) {
    setBusy(false, `Could not load session: ${error.message}`);
  }
}

async function sendMessage(content) {
  messages.push({ role: "user", content });
  saveLocalState();
  setBusy(true, "Agent is thinking...");

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: content,
        session_id: sessionId || null,
      }),
    });

    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "The server returned an error.");
    }

    sessionId = payload.session_id;
    messages.push({ role: "assistant", content: payload.response, images: payload.images || [] });
    messagesBySession[sessionId] = messages;
    saveLocalState();
    setBusy(false, "Memory will be saved when you close the session.");
    await refreshSessions();
  } catch (error) {
    messages.push({
      role: "assistant",
      content: `I could not complete that request: ${error.message}`,
    });
    saveLocalState();
    setBusy(false, "Request failed.");
  }
}

async function closeSession({ appendNotice = true } = {}) {
  if (!sessionId || busy) {
    return false;
  }

  const closingSessionId = sessionId;
  setBusy(true, "Closing session and saving memory...");
  try {
    const response = await fetch(`/sessions/${encodeURIComponent(closingSessionId)}`, {
      method: "DELETE",
    });
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not close the session.");
    }

    sessionId = "";
    messages = appendNotice
      ? [{ role: "assistant", content: closeSessionMessage(payload) }]
      : [];
    delete messagesBySession[closingSessionId];
    saveLocalState();
    localStorage.removeItem(CURRENT_SESSION_KEY);
    setBusy(false, "Session closed.");
    await refreshSessions();
    return true;
  } catch (error) {
    messages.push({
      role: "assistant",
      content: `I could not close the session: ${error.message}`,
    });
    saveLocalState();
    setBusy(false, "Close session failed.");
    return false;
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = messageInput.value.trim();
  if (!content || busy) {
    return;
  }
  messageInput.value = "";
  messageInput.style.height = "48px";
  sendMessage(content);
});

messageInput.addEventListener("input", () => {
  messageInput.style.height = "48px";
  messageInput.style.height = `${Math.min(messageInput.scrollHeight, 160)}px`;
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

newChatButton.addEventListener("click", async () => {
  if (busy) {
    return;
  }

  sessionId = "";
  messages = [];
  saveLocalState();
  statusText.textContent = "Started a new conversation.";
  render();
});

closeSessionButton.addEventListener("click", closeSession);
refreshSessionsButton.addEventListener("click", refreshSessions);
sessionsListEl.addEventListener("click", (event) => {
  const item = event.target.closest(".session-item");
  if (!item) {
    return;
  }
  loadSession(item.dataset.sessionId);
});

render();
refreshSessions();
