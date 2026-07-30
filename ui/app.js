const messagesEl = document.querySelector("#messages");
const chatForm = document.querySelector("#chatForm");
const chatView = document.querySelector("#chatView");
const analyticsView = document.querySelector("#analyticsView");
const pretradeView = document.querySelector("#pretradeView");
const messageInput = document.querySelector("#messageInput");
const sendButton = document.querySelector("#sendButton");
const modelSelect = document.querySelector("#modelSelect");
const modelHelp = document.querySelector("#modelHelp");
const statusText = document.querySelector("#statusText");
const viewTitle = document.querySelector("#viewTitle");
const sessionIdEl = document.querySelector("#sessionId");
const activeWalletLabel = document.querySelector("#activeWalletLabel");
const newChatButton = document.querySelector("#newChatButton");
const closeSessionButton = document.querySelector("#closeSessionButton");
const refreshSessionsButton = document.querySelector("#refreshSessionsButton");
const refreshAnalyticsButton = document.querySelector("#refreshAnalyticsButton");
const sessionsListEl = document.querySelector("#sessionsList");
const walletTabsEl = document.querySelector("#walletTabs");
const chatTab = document.querySelector("#chatTab");
const analyticsTab = document.querySelector("#analyticsTab");
const pretradeTab = document.querySelector("#pretradeTab");
const analyticsHeading = document.querySelector("#analyticsHeading");
const analyticsStatus = document.querySelector("#analyticsStatus");
const analyticsSectionTabsEl = document.querySelector("#analyticsSectionTabs");
const analyticsContent = document.querySelector("#analyticsContent");
const pretradeContent = document.querySelector("#pretradeContent");

const WALLET_IDS = ["MASR41", "MASR54", "MASR73", "MISR50"];
const DEFAULT_WALLET_ID = "MASR41";
const CURRENT_WALLET_KEY = "portfolio-agent-active-wallet";
const CURRENT_VIEW_KEY = "portfolio-agent-active-view";
const CURRENT_MODEL_KEY = "portfolio-agent-preferred-model";
const ACTIVE_ANALYTICS_SECTION_KEY = "portfolio-agent-active-analytics-section-v2";
const SESSION_BY_WALLET_KEY = "portfolio-agent-session-by-wallet";
const LEGACY_SESSION_KEY = "portfolio-agent-session-id";
const LEGACY_MESSAGES_KEY = "portfolio-agent-messages";
const SESSION_MESSAGES_KEY = "portfolio-agent-messages-by-session";
const SVG_NS = "http://www.w3.org/2000/svg";

function readStoredJson(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key) || JSON.stringify(fallback));
  } catch {
    return fallback;
  }
}

let activeWalletId = localStorage.getItem(CURRENT_WALLET_KEY) || DEFAULT_WALLET_ID;
if (!WALLET_IDS.includes(activeWalletId)) {
  activeWalletId = DEFAULT_WALLET_ID;
}
let activeView = localStorage.getItem(CURRENT_VIEW_KEY) || "chat";
if (!new Set(["chat", "analytics", "pretrade"]).has(activeView)) {
  activeView = "chat";
}
let sessionIdsByWallet = readStoredJson(SESSION_BY_WALLET_KEY, {});
let activeAnalyticsSectionId = localStorage.getItem(ACTIVE_ANALYTICS_SECTION_KEY) || "portfolio_performance";
const legacySessionId = localStorage.getItem(LEGACY_SESSION_KEY) || "";
if (!sessionIdsByWallet[DEFAULT_WALLET_ID] && legacySessionId) {
  sessionIdsByWallet[DEFAULT_WALLET_ID] = legacySessionId;
}
let sessionId = sessionIdsByWallet[activeWalletId] || "";
let messagesBySession = readStoredJson(SESSION_MESSAGES_KEY, {});
let messages = sessionId
  ? messagesBySession[sessionId] || readStoredJson(LEGACY_MESSAGES_KEY, [])
  : [];
let activeSessions = [];
let modelCatalog = [];
let defaultModelId = "";
let selectedModelId = localStorage.getItem(CURRENT_MODEL_KEY) || "";
let walletCatalog = WALLET_IDS.map((walletId) => ({ wallet_id: walletId, analytics_available: false }));
let analyticsByWallet = {};
let analyticsLoading = false;
let busy = false;
let activePortfolioChangePeriod = "1W";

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

function createElement(tagName, className = "", text = "") {
  const element = document.createElement(tagName);
  if (className) {
    element.className = className;
  }
  if (text !== "") {
    element.textContent = text;
  }
  return element;
}

function createSvgElement(tagName, attributes = {}) {
  const element = document.createElementNS(SVG_NS, tagName);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, String(value));
  }
  return element;
}

function saveLocalState() {
  if (sessionId) {
    messagesBySession[sessionId] = messages;
    sessionIdsByWallet[activeWalletId] = sessionId;
  } else {
    delete sessionIdsByWallet[activeWalletId];
  }
  localStorage.setItem(CURRENT_WALLET_KEY, activeWalletId);
  localStorage.setItem(CURRENT_VIEW_KEY, activeView);
  if (selectedModelId) {
    localStorage.setItem(CURRENT_MODEL_KEY, selectedModelId);
  }
  localStorage.setItem(ACTIVE_ANALYTICS_SECTION_KEY, activeAnalyticsSectionId);
  localStorage.setItem(SESSION_BY_WALLET_KEY, JSON.stringify(sessionIdsByWallet));
  localStorage.setItem(SESSION_MESSAGES_KEY, JSON.stringify(messagesBySession));
  localStorage.setItem(LEGACY_MESSAGES_KEY, JSON.stringify(messages));
  localStorage.removeItem(LEGACY_SESSION_KEY);
}

function modelLabel(modelId) {
  return modelCatalog.find((model) => model.id === modelId)?.label || modelId || "Unknown model";
}

function syncModelFromActiveSession() {
  if (!sessionId) return;
  const currentSession = activeSessions.find((session) => session.session_id === sessionId);
  if (currentSession?.model_id) {
    selectedModelId = currentSession.model_id;
  }
}

function renderModelSelector() {
  modelSelect.innerHTML = "";
  if (!modelCatalog.length) {
    const option = document.createElement("option");
    option.textContent = "Models unavailable";
    option.value = "";
    modelSelect.appendChild(option);
    modelSelect.disabled = true;
    modelHelp.textContent = "The configured model catalog could not be loaded.";
    return;
  }

  if (!modelCatalog.some((model) => model.id === selectedModelId)) {
    selectedModelId = defaultModelId || modelCatalog[0].id;
  }
  for (const model of modelCatalog) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = `${model.priority}. ${model.label}`;
    modelSelect.appendChild(option);
  }
  modelSelect.value = selectedModelId;
  modelSelect.disabled = busy || Boolean(sessionId);
  modelHelp.textContent = sessionId
    ? "Locked for this session; start a new chat to switch."
    : "Preferred first; other configured models are automatic fallbacks.";
}

function currentSessionLabel() {
  if (!sessionId) {
    return "New conversation";
  }
  const currentSession = activeSessions.find((session) => session.session_id === sessionId);
  return currentSession?.last_user_message || "Active conversation";
}

function walletStatus(walletId) {
  return walletCatalog.find((wallet) => wallet.wallet_id === walletId) || {
    wallet_id: walletId,
    analytics_available: false,
  };
}

function walletSessions() {
  return activeSessions.filter((session) => (session.wallet_id || DEFAULT_WALLET_ID) === activeWalletId);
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
          modelId: message.response_metadata?.model || "",
        };
      }
      return null;
    })
    .filter(Boolean);
}

function cleanModelText(value) {
  return String(value || "")
    .replace(/\r\n/g, "\n")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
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
      field.appendChild(createElement("span", "answer-card-label", headers[index] || "Details"));
      const items = splitCellItems(value);
      field.appendChild(items.length > 1 ? renderList(items.map((item) => `- ${item}`)) : renderParagraph(value));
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

function renderChat() {
  sessionIdEl.textContent = currentSessionLabel();
  activeWalletLabel.textContent = activeWalletId;
  renderModelSelector();
  closeSessionButton.disabled = !sessionId || busy;
  sendButton.disabled = busy || !selectedModelId;
  refreshSessionsButton.disabled = busy;
  newChatButton.disabled = busy;
  messagesEl.innerHTML = "";
  if (messages.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.append(
      createElement("h3", "", `Start a ${activeWalletId} conversation`),
      createElement("p", "", "Ask about compliance, risk exposure, holdings, policy violations, or this portfolio's analytics."),
    );
    messagesEl.appendChild(empty);
  } else {
    for (const message of messages) {
      const item = document.createElement("article");
      item.className = `message ${message.role}`;
      const avatar = createElement("div", "avatar", message.role === "user" ? "You" : "AI");
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.appendChild(renderMessageContent(message.content));
      if (message.role === "assistant" && message.modelId) {
        bubble.appendChild(
          createElement("span", "model-badge", `Answered by ${modelLabel(message.modelId)}`),
        );
      }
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
          figure.append(chart, createElement("figcaption", "", image.explanation || image.title || "Generated chart"));
          imageList.appendChild(figure);
        }
        item.appendChild(imageList);
      }
      messagesEl.appendChild(item);
    }
  }
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderSessionsList() {
  sessionsListEl.innerHTML = "";
  const currentWalletSessions = walletSessions();
  if (currentWalletSessions.length === 0) {
    sessionsListEl.appendChild(createElement("p", "sessions-empty", `No active ${activeWalletId} sessions yet.`));
    return;
  }
  for (const [index, session] of currentWalletSessions.entries()) {
    const item = document.createElement("button");
    item.className = `session-item${session.session_id === sessionId ? " active" : ""}`;
    item.type = "button";
    item.disabled = busy;
    item.dataset.sessionId = session.session_id;
    item.append(
      createElement("span", "session-name", `Conversation ${index + 1}`),
      createElement("span", "session-meta", session.last_user_message || `${session.message_count} messages`),
      createElement("span", "session-model", modelLabel(session.model_id)),
    );
    sessionsListEl.appendChild(item);
  }
}

function renderWalletTabs() {
  walletTabsEl.innerHTML = "";
  for (const walletId of WALLET_IDS) {
    const wallet = walletStatus(walletId);
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = `wallet-tab${walletId === activeWalletId ? " active" : ""}`;
    tab.dataset.walletId = walletId;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", String(walletId === activeWalletId));
    tab.disabled = busy;
    tab.append(createElement("span", "wallet-tab-name", walletId));
    const status = createElement(
      "span",
      `wallet-tab-status ${wallet.analytics_available ? "available" : "unavailable"}`,
      wallet.analytics_available ? "Analytics ready" : "Awaiting analytics",
    );
    tab.appendChild(status);
    walletTabsEl.appendChild(tab);
  }
}

function setView(nextView) {
  activeView = nextView;
  chatView.hidden = activeView !== "chat";
  analyticsView.hidden = activeView !== "analytics";
  pretradeView.hidden = activeView !== "pretrade";
  chatTab.classList.toggle("active", activeView === "chat");
  analyticsTab.classList.toggle("active", activeView === "analytics");
  pretradeTab.classList.toggle("active", activeView === "pretrade");
  chatTab.setAttribute("aria-selected", String(activeView === "chat"));
  analyticsTab.setAttribute("aria-selected", String(activeView === "analytics"));
  pretradeTab.setAttribute("aria-selected", String(activeView === "pretrade"));
  viewTitle.textContent = activeView === "chat"
    ? "Portfolio chat"
    : activeView === "analytics"
      ? "Portfolio analytics"
      : "Pre-trade what-if";
  saveLocalState();
  if (activeView === "analytics") {
    loadAnalytics();
  }
  if (activeView === "pretrade") {
    pretradeWorkspace.activate(activeWalletId);
  }
}

function setBusy(nextBusy, label = "") {
  busy = nextBusy;
  statusText.textContent = label || `Ready to analyze ${activeWalletId}.`;
  renderChat();
  renderSessionsList();
  renderWalletTabs();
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

async function refreshWalletCatalog() {
  try {
    const response = await fetch("/wallets");
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load wallets.");
    }
    walletCatalog = payload.wallets || walletCatalog;
    renderWalletTabs();
  } catch (error) {
    statusText.textContent = `Could not refresh wallet status: ${error.message}`;
  }
}

async function refreshModelCatalog() {
  try {
    const response = await fetch("/llm/models");
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load configured models.");
    }
    modelCatalog = Array.isArray(payload.models) ? payload.models : [];
    defaultModelId = payload.default_model_id || modelCatalog[0]?.id || "";
    syncModelFromActiveSession();
    renderModelSelector();
    renderSessionsList();
    saveLocalState();
  } catch (error) {
    modelCatalog = [];
    defaultModelId = "";
    selectedModelId = "";
    renderModelSelector();
    statusText.textContent = `Could not load LLM models: ${error.message}`;
  }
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
    syncModelFromActiveSession();
    renderChat();
    renderSessionsList();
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
    const sessionWalletId = payload.state?.wallet_id || DEFAULT_WALLET_ID;
    if (sessionWalletId !== activeWalletId) {
      throw new Error(`This session belongs to ${sessionWalletId}.`);
    }
    sessionId = payload.session_id;
    selectedModelId = payload.state?.llm_model_id || selectedModelId || defaultModelId;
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
        wallet_id: activeWalletId,
        model_id: selectedModelId || null,
      }),
    });
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "The server returned an error.");
    }
    sessionId = payload.session_id;
    selectedModelId = payload.model_id || selectedModelId;
    messages.push({
      role: "assistant",
      content: payload.response,
      images: payload.images || [],
      modelId: payload.resolved_model_id || payload.model_id || "",
    });
    messagesBySession[sessionId] = messages;
    saveLocalState();
    setBusy(false, "Memory will be saved when you close the session.");
    await refreshSessions();
  } catch (error) {
    messages.push({ role: "assistant", content: `I could not complete that request: ${error.message}` });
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
    const response = await fetch(`/sessions/${encodeURIComponent(closingSessionId)}`, { method: "DELETE" });
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Could not close the session.");
    }
    sessionId = "";
    messages = appendNotice ? [{ role: "assistant", content: closeSessionMessage(payload) }] : [];
    delete messagesBySession[closingSessionId];
    saveLocalState();
    setBusy(false, "Session closed.");
    await refreshSessions();
    return true;
  } catch (error) {
    messages.push({ role: "assistant", content: `I could not close that session: ${error.message}` });
    saveLocalState();
    setBusy(false, "Close session failed.");
    return false;
  }
}

function selectWallet(nextWalletId) {
  if (!WALLET_IDS.includes(nextWalletId) || nextWalletId === activeWalletId || busy) {
    return;
  }
  saveLocalState();
  activeWalletId = nextWalletId;
  sessionId = sessionIdsByWallet[activeWalletId] || "";
  syncModelFromActiveSession();
  messages = sessionId ? messagesBySession[sessionId] || [] : [];
  statusText.textContent = `${activeWalletId} is now the active portfolio.`;
  analyticsByWallet[activeWalletId] = undefined;
  saveLocalState();
  renderWalletTabs();
  renderChat();
  renderSessionsList();
  refreshSessions();
  if (activeView === "analytics") {
    loadAnalytics(true);
  }
  if (activeView === "pretrade") {
    pretradeWorkspace.setWallet(activeWalletId);
  }
}

function toNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatNumber(value, maximumFractionDigits = 2) {
  const number = toNumber(value);
  if (number === null) {
    return "Not available";
  }
  return new Intl.NumberFormat(undefined, { maximumFractionDigits }).format(number);
}

function formatPercent(value, { rawRate = false } = {}) {
  const number = toNumber(value);
  return number === null ? "Not available" : `${formatNumber(rawRate ? number * 100 : number)}%`;
}

function formatDate(value) {
  if (!value) {
    return "Not available";
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? String(value)
    : new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "numeric" }).format(date);
}

function metricLabel(key) {
  const overrides = {
    initial_portfolio_value: "Initial portfolio value",
    current_portfolio_value: "Current portfolio value",
    total_return: "Total return",
    benchmark_egx_total_return: "EGX benchmark total return",
    annualized_portfolio_volatility: "Annualized portfolio volatility",
    annualized_benchmark_volatility: "Annualized benchmark volatility",
    max_drawdown_from_beginning: "Maximum portfolio drawdown",
    max_drawdown_from_begining_egx: "Maximum EGX drawdown",
    active_shares: "Active share",
  };
  if (overrides[key]) {
    return overrides[key];
  }
  return String(key)
    .replace(/_/g, " ")
    .replace(/\bEgx\b/gi, "EGX")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function createSection(title, description = "") {
  const section = document.createElement("section");
  section.className = "dashboard-section";
  const header = document.createElement("div");
  header.className = "section-heading";
  header.appendChild(createElement("h4", "", title));
  if (description) {
    header.appendChild(createElement("p", "", description));
  }
  section.appendChild(header);
  return section;
}

function createKpi(label, value, comparison = "", tone = "") {
  const card = document.createElement("article");
  card.className = `kpi-card${tone ? ` ${tone}` : ""}`;
  card.append(createElement("span", "kpi-label", label), createElement("strong", "kpi-value", value));
  if (comparison) {
    card.appendChild(createElement("span", "kpi-comparison", comparison));
  }
  return card;
}

function signalCell(value, formatter = formatNumber, { inverse = false } = {}) {
  const numericValue = toNumber(value);
  const direction = numericValue === null || numericValue === 0
    ? "neutral"
    : (numericValue > 0) !== inverse ? "positive" : "negative";
  return {
    text: formatter(value),
    className: `signal-cell ${direction}`,
  };
}

function formatPresentationValue(value, format) {
  if (format === "decimal_percent") {
    return formatPercent(value, { rawRate: true });
  }
  if (format === "percent") {
    return formatPercent(value);
  }
  if (format === "text") {
    return value === null || value === undefined ? "Not available" : String(value);
  }
  return formatNumber(value);
}

function presentationSignalCell(value, format) {
  return signalCell(value, (currentValue) => formatPresentationValue(currentValue, format));
}

function makeTable(headers, rows) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-scroll";
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const header of headers) {
    headRow.appendChild(createElement("th", "", header));
  }
  head.appendChild(headRow);
  table.appendChild(head);
  const body = document.createElement("tbody");
  for (const row of rows) {
    const rowEl = document.createElement("tr");
    for (const cell of row) {
      const normalizedCell = cell && typeof cell === "object" && !Array.isArray(cell)
        ? cell
        : { text: cell };
      rowEl.appendChild(createElement("td", normalizedCell.className || "", normalizedCell.text ?? ""));
    }
    body.appendChild(rowEl);
  }
  table.appendChild(body);
  wrapper.appendChild(table);
  return wrapper;
}

function pairSeries(value, transform = (point) => point) {
  if (!Array.isArray(value)) {
    return [];
  }
  return value
    .filter((point) => Array.isArray(point) && point.length >= 2 && toNumber(point[1]) !== null)
    .map((point) => ({ date: String(point[0]), value: transform(toNumber(point[1])) }))
    .filter((point) => toNumber(point.value) !== null);
}

function tableSeries(value, field, transform = (point) => point) {
  if (!Array.isArray(value)) {
    return [];
  }
  return value
    .filter((row) => row && typeof row === "object" && toNumber(row[field]) !== null)
    .map((row) => ({ date: String(row.date), value: transform(toNumber(row[field])) }));
}

function normalizeSeries(portfolio, benchmark) {
  const makeGrowth = (series) => {
    let value = 100;
    return series.map((point) => {
      value *= 1 + point.value;
      return { date: point.date, value };
    });
  };
  return { portfolio: makeGrowth(portfolio), benchmark: makeGrowth(benchmark) };
}

function createLineChart({ title, description = "", series, valueFormatter = formatNumber }) {
  const chart = document.createElement("section");
  chart.className = "analytics-chart";
  chart.appendChild(createElement("h5", "", title));
  if (description) {
    chart.appendChild(createElement("p", "chart-description", description));
  }
  const usableSeries = series.filter((item) => item.points?.length);
  if (!usableSeries.length) {
    chart.appendChild(createElement("p", "chart-empty", "No temporal values are available for this chart."));
    return chart;
  }
  const labels = [...new Set(usableSeries.flatMap((item) => item.points.map((point) => point.date)))].sort();
  const values = usableSeries.flatMap((item) => item.points.map((point) => point.value));
  let minValue = Math.min(...values);
  let maxValue = Math.max(...values);
  const spread = maxValue - minValue;
  const padding = spread === 0 ? Math.max(Math.abs(maxValue) * 0.1, 1) : spread * 0.12;
  minValue -= padding;
  maxValue += padding;
  const width = 720;
  const height = 280;
  const margin = { top: 18, right: 20, bottom: 45, left: 66 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xForDate = (date) => margin.left + (labels.length <= 1 ? plotWidth / 2 : (labels.indexOf(date) / (labels.length - 1)) * plotWidth);
  const yForValue = (value) => margin.top + ((maxValue - value) / (maxValue - minValue)) * plotHeight;
  const svg = createSvgElement("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  svg.classList.add("line-chart-svg");
  for (let index = 0; index <= 4; index += 1) {
    const value = minValue + ((maxValue - minValue) * index) / 4;
    const y = yForValue(value);
    svg.appendChild(createSvgElement("line", { x1: margin.left, x2: width - margin.right, y1: y, y2: y, class: "chart-grid" }));
    const label = createSvgElement("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", class: "chart-axis-label" });
    label.textContent = valueFormatter(value);
    svg.appendChild(label);
  }
  const tickIndexes = [...new Set([0, Math.floor((labels.length - 1) / 2), labels.length - 1])];
  for (const index of tickIndexes) {
    if (labels[index] === undefined) continue;
    const label = createSvgElement("text", { x: xForDate(labels[index]), y: height - 18, "text-anchor": "middle", class: "chart-axis-label" });
    label.textContent = formatDate(labels[index]);
    svg.appendChild(label);
  }
  for (const item of usableSeries) {
    const pathData = item.points.map((point, index) => `${index === 0 ? "M" : "L"}${xForDate(point.date)},${yForValue(point.value)}`).join(" ");
    svg.appendChild(createSvgElement("path", { d: pathData, fill: "none", stroke: item.color, "stroke-width": 3, class: "chart-series" }));
  }
  const tooltip = createElement("div", "chart-tooltip");
  tooltip.hidden = true;
  const overlay = createSvgElement("rect", { x: margin.left, y: margin.top, width: plotWidth, height: plotHeight, fill: "transparent", class: "chart-overlay" });
  overlay.addEventListener("pointermove", (event) => {
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const local = point.matrixTransform(svg.getScreenCTM().inverse());
    const index = Math.max(0, Math.min(labels.length - 1, Math.round(((local.x - margin.left) / plotWidth) * Math.max(labels.length - 1, 1))));
    const date = labels[index];
    const lines = usableSeries.map((item) => {
      const match = item.points.find((entry) => entry.date === date);
      return match ? `${item.name}: ${valueFormatter(match.value)}` : "";
    }).filter(Boolean);
    tooltip.textContent = `${formatDate(date)}\n${lines.join("\n")}`;
    tooltip.hidden = false;
  });
  overlay.addEventListener("pointerleave", () => { tooltip.hidden = true; });
  svg.appendChild(overlay);
  const stage = document.createElement("div");
  stage.className = "chart-stage";
  stage.append(svg, tooltip);
  chart.appendChild(stage);
  const legend = document.createElement("div");
  legend.className = "chart-legend";
  for (const item of usableSeries) {
    const label = createElement("span", "chart-legend-item");
    const swatch = document.createElement("i");
    swatch.style.backgroundColor = item.color;
    label.append(swatch, document.createTextNode(item.name));
    legend.appendChild(label);
  }
  chart.appendChild(legend);
  return chart;
}

function renderObjectMetric(value) {
  if (value === null || value === undefined) {
    return createElement("span", "unavailable-value", "Not available");
  }
  if (typeof value !== "object") {
    return createElement("span", "metric-raw-value", String(value));
  }
  if (Array.isArray(value)) {
    if (!value.length) return createElement("span", "metric-raw-value", "No values");
    if (value.every((item) => Array.isArray(item))) {
      const columns = Array.from({ length: Math.max(...value.map((item) => item.length)) }, (_, index) => `Value ${index + 1}`);
      return makeTable(columns, value.map((row) => row.map((item) => item === null ? "Not available" : String(item))));
    }
    if (value.every((item) => item && typeof item === "object" && !Array.isArray(item))) {
      const columns = [...new Set(value.flatMap((item) => Object.keys(item)))];
      return makeTable(columns.map(metricLabel), value.map((item) => columns.map((key) => item[key] === null || item[key] === undefined ? "Not available" : String(item[key]))));
    }
    const list = document.createElement("ul");
    list.className = "metric-list";
    value.forEach((item) => list.appendChild(createElement("li", "", item === null ? "Not available" : String(item))));
    return list;
  }
  const rows = Object.entries(value).map(([key, item]) => [metricLabel(key), item === null || item === undefined ? "Not available" : Array.isArray(item) || typeof item === "object" ? JSON.stringify(item) : String(item)]);
  return makeTable(["Metric", "Value"], rows);
}

function addMetricGrid(section, metrics) {
  const grid = document.createElement("div");
  grid.className = "metric-grid";
  for (const metric of metrics) {
    const card = document.createElement("article");
    card.className = "metric-card";
    card.append(createElement("span", "metric-card-label", metric.label), createElement("strong", "metric-card-value", metric.value));
    grid.appendChild(card);
  }
  section.appendChild(grid);
}

function addOverview(analytics) {
  const section = createSection("Portfolio snapshot", `${formatDate(analytics.initial_date)} – ${formatDate(analytics.last_date)}`);
  const grid = document.createElement("div");
  grid.className = "kpi-grid";
  grid.append(
    createKpi("Current portfolio value", formatNumber(analytics.current_portfolio_value), `Initial: ${formatNumber(analytics.initial_portfolio_value)}`),
    createKpi("Portfolio total return", formatPercent(analytics.total_return), `EGX: ${formatPercent(analytics.benchmark_egx_total_return)}`, toNumber(analytics.total_return) >= 0 ? "positive" : "negative"),
    createKpi("Annualized volatility", formatPercent(analytics.annualized_portfolio_volatility), `EGX: ${formatPercent(analytics.annualized_benchmark_volatility)}`),
    createKpi("Maximum drawdown", formatPercent(analytics.max_drawdown_from_beginning), `EGX: ${formatPercent(analytics.max_drawdown_from_begining_egx)}`, "negative"),
    createKpi("Active share", formatPercent(analytics.active_shares), "Portfolio vs benchmark weights"),
    createKpi("Exposure / cash", `${formatPercent(analytics.exposure, { rawRate: true })} / ${formatPercent(analytics.cash, { rawRate: true })}`),
  );
  section.appendChild(grid);
  analyticsContent.appendChild(section);
}

function addTemporalAnalytics(analytics) {
  const section = createSection("Performance and risk over time", "Portfolio and EGX series are visualized together wherever both are available.");
  const charts = document.createElement("div");
  charts.className = "chart-grid";
  const portfolioReturns = pairSeries(analytics.portfolio_growth_return_daily);
  const benchmarkReturns = pairSeries(analytics.benchmark_egx_daily_return);
  const growth = normalizeSeries(portfolioReturns, benchmarkReturns);
  charts.append(
    createLineChart({ title: "Normalized growth", description: "Growth of 100 from the available daily return series.", valueFormatter: formatNumber, series: [
      { name: "Portfolio", color: "#147a73", points: growth.portfolio },
      { name: "EGX benchmark", color: "#5c6ac4", points: growth.benchmark },
    ] }),
    createLineChart({ title: "Daily returns", valueFormatter: formatPercent, series: [
      { name: "Portfolio", color: "#147a73", points: portfolioReturns.map((point) => ({ ...point, value: point.value * 100 })) },
      { name: "EGX benchmark", color: "#5c6ac4", points: benchmarkReturns.map((point) => ({ ...point, value: point.value * 100 })) },
    ] }),
    createLineChart({ title: "Monthly returns", valueFormatter: formatPercent, series: [
      { name: "Portfolio", color: "#147a73", points: pairSeries((analytics.available_years || []).flatMap((year) => analytics[`${year}_monthly_return`] || [])) },
      { name: "EGX benchmark", color: "#5c6ac4", points: pairSeries((analytics.benchmark_egx_available_years || []).flatMap((year) => analytics[`benchmark_egx_${year}_monthly_return`] || [])) },
    ] }),
    createLineChart({ title: "Daily net profit", description: "Portfolio-only time series.", valueFormatter: formatNumber, series: [
      { name: "Portfolio", color: "#d08a26", points: pairSeries(analytics.portfolio_daily_net_profit) },
    ] }),
    createLineChart({ title: "Rolling mean return", valueFormatter: formatPercent, series: [
      { name: "Portfolio", color: "#147a73", points: tableSeries(analytics.portfolio_time_series_analysis, "portfolio_rolling_mean", (value) => value * 100) },
      { name: "EGX benchmark", color: "#5c6ac4", points: tableSeries(analytics.benchmark_egx_time_series_analysis, "benchmark_egx_rolling_mean", (value) => value * 100) },
    ] }),
    createLineChart({ title: "Rolling volatility", valueFormatter: formatPercent, series: [
      { name: "Portfolio", color: "#147a73", points: tableSeries(analytics.portfolio_time_series_analysis, "portfolio_rolling_std", (value) => value * 100) },
      { name: "EGX benchmark", color: "#5c6ac4", points: tableSeries(analytics.benchmark_egx_time_series_analysis, "benchmark_egx_rolling_std", (value) => value * 100) },
    ] }),
    createLineChart({ title: "Rolling downside deviation", valueFormatter: formatPercent, series: [
      { name: "Portfolio", color: "#147a73", points: tableSeries(analytics.portfolio_time_series_analysis, "portfolio_rolling_downside_std", (value) => value * 100) },
      { name: "EGX benchmark", color: "#5c6ac4", points: tableSeries(analytics.benchmark_egx_time_series_analysis, "benchmark_egx_rolling_downside_std", (value) => value * 100) },
    ] }),
    createLineChart({ title: "Rolling Sharpe ratio", valueFormatter: formatNumber, series: [
      { name: "Portfolio", color: "#147a73", points: tableSeries(analytics.portfolio_time_series_analysis, "portfolio_rolling_sharpe") },
      { name: "EGX benchmark", color: "#5c6ac4", points: tableSeries(analytics.benchmark_egx_time_series_analysis, "benchmark_egx_rolling_sharpe") },
    ] }),
    createLineChart({ title: "Rolling Sortino ratio", valueFormatter: formatNumber, series: [
      { name: "Portfolio", color: "#147a73", points: tableSeries(analytics.portfolio_time_series_analysis, "portfolio_rolling_sortino") },
      { name: "EGX benchmark", color: "#5c6ac4", points: tableSeries(analytics.benchmark_egx_time_series_analysis, "benchmark_egx_rolling_sortino") },
    ] }),
  );
  section.appendChild(charts);
  analyticsContent.appendChild(section);
}

function addMarketRisk(analytics) {
  const section = createSection("Market risk", "Risk measures calculated for this wallet and its benchmark. EWMA values are the latest annualized estimates supplied by this wallet JSON; it does not contain an EWMA time series.");
  addMetricGrid(section, [
    { label: "Tracking error", value: formatPercent(analytics.tracking_error) },
    { label: "Beta", value: formatNumber(analytics.beta) },
    { label: "Correlation", value: formatNumber(analytics.correlation) },
    { label: "Latest portfolio EWMA volatility", value: formatPercent(analytics.portfolio_ewma_volatility) },
    { label: "Latest EGX EWMA volatility", value: formatPercent(analytics.benchmark_ewma_volatility) },
    { label: "Portfolio VaR (95%)", value: formatPercent(analytics.portfolio_historical_VaR_95) },
    { label: "Portfolio CVaR (95%)", value: formatPercent(analytics.portfolio_historical_CVaR_95) },
    { label: "Benchmark VaR (95%)", value: formatPercent(analytics.benchmark_historical_VaR_95) },
    { label: "Benchmark CVaR (95%)", value: formatPercent(analytics.benchmark_historical_CVaR_95) },
  ]);
  analyticsContent.appendChild(section);
}

function addRiskAdjustedPerformance(analytics) {
  const section = createSection("Risk-adjusted performance", "How much return the portfolio generated for the risk and drawdown it accepted.");
  addMetricGrid(section, [
    { label: "Information ratio", value: formatNumber(analytics.information_ratio) },
    { label: "Sharpe ratio", value: formatNumber(analytics.sharpe_ratio) },
    { label: "Sortino ratio", value: formatNumber(analytics.sortino_ratio) },
    { label: "Calmar ratio", value: formatNumber(analytics.calmar_ratio) },
    { label: "Gain over pain", value: formatNumber(analytics.gain_over_pain) },
    { label: "Portfolio quality", value: formatNumber(analytics.portfolio_quality_of_strategy) },
  ]);
  analyticsContent.appendChild(section);
}

function addDrawdownRisk(analytics) {
  const section = createSection("Drawdown risk", "Peak-to-trough losses across the available observation period.");
  addMetricGrid(section, [
    { label: "Portfolio max drawdown", value: formatPercent(analytics.max_drawdown_from_beginning) },
    { label: "Benchmark max drawdown", value: formatPercent(analytics.max_drawdown_from_begining_egx) },
    { label: "Portfolio 5-day drawdown", value: formatPercent(analytics.max_drawdown_last_5_days) },
    { label: "Portfolio 10-day drawdown", value: formatPercent(analytics.max_drawdown_last_10_days) },
    { label: "Longest drawdown period", value: formatNumber(analytics.longest_drawdown_period) },
  ]);
  const charts = document.createElement("div");
  charts.className = "chart-grid single-chart-grid";
  charts.appendChild(createLineChart({ title: "Portfolio and benchmark drawdown", valueFormatter: formatPercent, series: [
    { name: "Portfolio", color: "#c45454", points: pairSeries(analytics.portfolio_daily_DrawDown, (value) => value * 100) },
    { name: "EGX benchmark", color: "#8c6bb1", points: pairSeries(analytics.benchmark_egx_daily_DrawDown, (value) => value * 100) },
  ] }));
  section.appendChild(charts);
  analyticsContent.appendChild(section);
}

function addBenchmarkComparison(analytics) {
  const section = createSection("Benchmark comparison", "Portfolio and EGX returns and benchmark-relative metrics at the current reporting date.");
  section.appendChild(makeTable(["Period", "Portfolio", "EGX benchmark"], [
    ["Daily", signalCell(analytics.Daily_return_portfolio, formatPercent), signalCell(analytics.Daily_return_egx, formatPercent)],
    ["Week (5 days)", signalCell(analytics["Week(5d)_return_portfolio"], formatPercent), signalCell(analytics["Week(5d)_return_egx"], formatPercent)],
    ["Month to date", signalCell(analytics.MTD_return_portfolio, formatPercent), signalCell(analytics.MTD_return_egx, formatPercent)],
    ["Quarter to date", signalCell(analytics.QTD_return_portfolio, formatPercent), signalCell(analytics.QTD_return_egx, formatPercent)],
    ["Year to date", signalCell(analytics.YTD_return_portfolio, formatPercent), signalCell(analytics.YTD_return_egx, formatPercent)],
  ]));
  analyticsContent.appendChild(section);
}

function createDataCard(title, description, table) {
  const card = document.createElement("article");
  card.className = "data-card";
  card.appendChild(createElement("h5", "", title));
  if (description) {
    card.appendChild(createElement("p", "data-card-description", description));
  }
  card.appendChild(table);
  return card;
}

function addHoldingsAndAllocation(analytics, presentation) {
  const schema = presentation?.allocation_concentration;
  const section = createSection(
    "Allocation and concentration",
    "Mapped from the wallet analytics so every allocation, return, and contribution is readable without exposing raw JSON arrays.",
  );
  const summary = Array.isArray(schema?.summary) ? schema.summary : [];
  if (summary.length) {
    const snapshot = document.createElement("div");
    snapshot.className = "kpi-grid allocation-summary-grid";
    for (const metric of summary) {
      snapshot.appendChild(createKpi(
        metric.label,
        formatPresentationValue(analytics[metric.key], metric.format),
        metric.description || "",
      ));
    }
    section.appendChild(snapshot);
  }

  const tables = schema?.tables || {};
  const performerGrid = document.createElement("div");
  performerGrid.className = "decision-table-grid allocation-table-grid";
  for (const key of [
    "worst_5_by_percentage_change",
    "top_5_by_percentage_change",
    "worst_5_by_value_change",
    "top_5_by_value_change",
  ]) {
    const config = tables[key];
    const rows = analytics[key];
    if (!config || !Array.isArray(rows) || !rows.length) continue;
    performerGrid.appendChild(createDataCard(
      config.title,
      config.description,
      makeTable(config.columns, rows.map((row) => [
        row?.[0] ?? "Not available",
        presentationSignalCell(row?.[1], config.format),
      ])),
    ));
  }
  if (performerGrid.childElementCount) {
    section.appendChild(performerGrid);
  }

  const allocationGrid = document.createElement("div");
  allocationGrid.className = "decision-table-grid allocation-table-grid";
  for (const key of ["sector_asset_allocation", "top_20_holding"]) {
    const config = tables[key];
    const values = analytics[key];
    if (!config || !values || typeof values !== "object" || Array.isArray(values)) continue;
    allocationGrid.appendChild(createDataCard(
      config.title,
      config.description,
      makeTable(
        config.columns.map((column) => column.label),
        Object.entries(values).map(([name, row]) => config.columns.map((column) => {
          if (column.source === "name") return name;
          const value = row?.[column.index];
          return column.signal
            ? presentationSignalCell(value, column.format)
            : formatPresentationValue(value, column.format);
        })),
      ),
    ));
  }
  const activeWeightConfig = tables.top_10_by_weight_diff;
  const activeWeights = analytics.top_10_by_weight_diff;
  if (activeWeightConfig && Array.isArray(activeWeights) && activeWeights.length) {
    allocationGrid.appendChild(createDataCard(
      activeWeightConfig.title,
      activeWeightConfig.description,
      makeTable(activeWeightConfig.columns, activeWeights.map((row) => [
        row.stock_name || row.ISIN || "Not available",
        formatPercent(row.portfolio_weight, { rawRate: true }),
        formatPercent(row.benchmark_egx_weight, { rawRate: true }),
        presentationSignalCell(row.weight_diff, "decimal_percent"),
      ])),
    ));
  }
  if (allocationGrid.childElementCount) {
    section.appendChild(allocationGrid);
  }
  analyticsContent.appendChild(section);
}

const CHANGE_PERIODS = ["1W", "2W", "3W", "1M", "3M", "6M", "1Y"];
const HIDDEN_RAW_TEMPORAL_METRICS = new Set([
  "portfolio_daily_DrawDown",
  "benchmark_egx_daily_DrawDown",
]);

function createStockChangeGroup(label, stocks, tone) {
  const group = document.createElement("div");
  group.className = `stock-change-group ${tone}`;
  const values = Array.isArray(stocks) ? stocks : stocks === null || stocks === undefined ? null : [stocks];
  const heading = createElement("strong", "stock-change-label", `${label}${values ? ` (${values.length})` : ""}`);
  group.appendChild(heading);
  const list = document.createElement("div");
  list.className = "stock-pill-list";
  if (values === null) {
    list.appendChild(createElement("span", "stock-pill unavailable", "Not available"));
  } else if (!values.length) {
    list.appendChild(createElement("span", "stock-pill neutral", "None"));
  } else {
    for (const stock of values) {
      list.appendChild(createElement("span", `stock-pill ${tone}`, String(stock)));
    }
  }
  group.appendChild(list);
  return group;
}

function normalizeCommonStockRows(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return [];
  }
  return Object.entries(value).map(([stock, fields]) => {
    const values = Array.isArray(fields)
      ? Object.fromEntries(fields.filter((field) => Array.isArray(field) && field.length >= 2))
      : fields;
    return { stock, ...values };
  });
}

function addPortfolioChanges(analytics) {
  const section = createSection("Portfolio changes and stock continuity", "Green marks added/increasing exposure or favorable movement; red marks removals/decreases or unfavorable movement.");
  if (!CHANGE_PERIODS.includes(activePortfolioChangePeriod)) {
    activePortfolioChangePeriod = CHANGE_PERIODS[0];
  }
  const periodTabs = document.createElement("div");
  periodTabs.className = "change-period-tabs";
  periodTabs.setAttribute("role", "tablist");
  for (const tabPeriod of CHANGE_PERIODS) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = `change-period-tab${tabPeriod === activePortfolioChangePeriod ? " active" : ""}`;
    tab.textContent = tabPeriod;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", String(tabPeriod === activePortfolioChangePeriod));
    tab.addEventListener("click", () => {
      if (tabPeriod === activePortfolioChangePeriod) return;
      activePortfolioChangePeriod = tabPeriod;
      renderAnalytics();
    });
    periodTabs.appendChild(tab);
  }
  section.appendChild(periodTabs);

  const period = activePortfolioChangePeriod;
  const card = document.createElement("article");
  card.className = "change-period-card";
  card.appendChild(createElement("h5", "", `${period} portfolio changes`));
    const groups = document.createElement("div");
    groups.className = "stock-change-groups";
    groups.append(
      createStockChangeGroup("Added", analytics[`${period}_added_stocks`], "positive"),
      createStockChangeGroup("Removed", analytics[`${period}_removed_stocks`], "negative"),
      createStockChangeGroup("Common", analytics[`${period}_common_stocks`], "neutral"),
    );
    card.appendChild(groups);
    const commonRows = normalizeCommonStockRows(analytics[`${period}_common_stocks_analytics`]);
    if (commonRows.length) {
      const tableTitle = createElement("h6", "", "Common-stock movement");
      card.appendChild(tableTitle);
      card.appendChild(makeTable(
        ["Stock", "Quantity Δ", "Allocation Δ", "Price change", "Market value change"],
        commonRows.map((row) => [
          row.stock,
          signalCell(row.diff_quantity),
          signalCell(row.diff_nav, (value) => formatPercent(value, { rawRate: true })),
          signalCell(row.price_change_perc, formatPercent),
          signalCell(row.market_value_change_perc, formatPercent),
        ]),
      ));
    }
  section.appendChild(card);
  analyticsContent.appendChild(section);
}

function tradeMetricCell(value, metric) {
  if (toNumber(value) === null) {
    return { text: "Not available", className: "signal-cell neutral" };
  }
  if (metric === "winners" || metric === "avg_win") {
    return { text: metric === "avg_win" ? formatPercent(value) : formatNumber(value), className: "signal-cell positive" };
  }
  if (metric === "losers" || metric === "avg_loss") {
    return { text: metric === "avg_loss" ? formatPercent(value) : formatNumber(value), className: "signal-cell negative" };
  }
  if (metric === "win_rate") {
    return { text: formatPercent(value), className: `signal-cell ${value >= 50 ? "positive" : "negative"}` };
  }
  if (metric === "loss_rate") {
    return { text: formatPercent(value), className: `signal-cell ${value <= 50 ? "positive" : "negative"}` };
  }
  return signalCell(value);
}

function addTradePerformance(analytics, positionType) {
  const isClosed = positionType === "closed";
  const section = createSection(
    isClosed ? "Closed-position performance" : "Opened-position performance",
    isClosed
      ? "Realized outcomes from positions that left the portfolio in each reporting window."
      : "Current outcomes from positions added during each reporting window.",
  );
  const periodGrid = document.createElement("div");
  periodGrid.className = "trade-period-grid";
  const metrics = [
    ["Winning positions", "number_of_winners", "winners"],
    ["Losing positions", "number_of_losers", "losers"],
    ["Win / loss count ratio", "number_of_win_loss_ratio", "ratio"],
    ["Win rate", "win_rate", "win_rate"],
    ["Loss rate", "loss_rate", "loss_rate"],
    ["Average winning return", "avg_win_return", "avg_win"],
    ["Average losing return", "avg_loss_return", "avg_loss"],
    ["Win / loss return ratio", "win_over_loss_ratio", "ratio"],
  ];
  for (const period of CHANGE_PERIODS) {
    const card = document.createElement("article");
    card.className = "trade-period-card";
    card.appendChild(createElement("h5", "", period));
    const rows = metrics.map(([label, key, tone]) => {
      const value = analytics[`${period}_${key}_${positionType}_analytics`];
      return [label, tradeMetricCell(value, tone)];
    });
    card.appendChild(makeTable(["Metric", "Value"], rows));
    periodGrid.appendChild(card);
  }
  section.appendChild(periodGrid);
  analyticsContent.appendChild(section);
}

function addSourceMetrics(sectionDefinition, analytics) {
  if (["time_series_and_trends", "holdings_and_allocation", "portfolio_changes", "closed_trade_performance", "open_position_performance"].includes(sectionDefinition.id)) {
    return;
  }
  const entries = (sectionDefinition.entries || []).filter(
    (entry) => Object.prototype.hasOwnProperty.call(analytics, entry.key)
      && entry.key !== "top_10_by_weight_diff"
      && !HIDDEN_RAW_TEMPORAL_METRICS.has(entry.key),
  );
  const sourceSection = createSection(
    `All ${sectionDefinition.headline || metricLabel(sectionDefinition.id)} metrics`,
    `${entries.length} source metrics in this section. Values are read directly from the wallet JSON.`,
  );
  const scalarEntries = entries.filter((entry) => analytics[entry.key] === null || typeof analytics[entry.key] !== "object");
  if (scalarEntries.length) {
    const grid = document.createElement("div");
    grid.className = "source-metric-grid";
    for (const entry of scalarEntries) {
      const card = document.createElement("article");
      card.className = "source-metric-card";
      const value = analytics[entry.key];
      card.append(
        createElement("strong", "source-metric-name", metricLabel(entry.key)),
        createElement("span", "source-metric-description", entry.description || ""),
        createElement("span", "source-metric-value", value === null ? "Not available" : typeof value === "number" ? formatNumber(value, 4) : String(value)),
      );
      grid.appendChild(card);
    }
    sourceSection.appendChild(grid);
  }
  const complexEntries = entries.filter((entry) => analytics[entry.key] !== null && typeof analytics[entry.key] === "object");
  if (complexEntries.length) {
    const complexList = document.createElement("div");
    complexList.className = "section-complex-metrics";
    for (const entry of complexEntries) {
      const metric = document.createElement("details");
      metric.className = "section-complex-metric";
      const summary = document.createElement("summary");
      summary.append(
        createElement("strong", "", metricLabel(entry.key)),
        createElement("span", "complex-metric-description", entry.description || ""),
      );
      metric.appendChild(summary);
      const body = document.createElement("div");
      body.className = "section-complex-body";
      body.appendChild(renderObjectMetric(analytics[entry.key]));
      metric.appendChild(body);
      complexList.appendChild(metric);
    }
    sourceSection.appendChild(complexList);
  }
  analyticsContent.appendChild(sourceSection);
}

function renderAnalyticsSectionTabs(sections) {
  analyticsSectionTabsEl.innerHTML = "";
  const sectionPriority = [
    "portfolio_performance",
    "benchmark_comparison",
    "market_risk",
    "drawdown_risk",
    "risk_adjusted_performance",
    "time_series_and_trends",
    "holdings_and_allocation",
    "portfolio_changes",
    "closed_trade_performance",
    "open_position_performance",
  ];
  const orderedSections = [...sections].sort(
    (left, right) => sectionPriority.indexOf(left.id) - sectionPriority.indexOf(right.id),
  );
  if (!orderedSections.some((section) => section.id === activeAnalyticsSectionId)) {
    activeAnalyticsSectionId = orderedSections[0]?.id || "";
  }
  for (const section of orderedSections) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = `analytics-section-tab${section.id === activeAnalyticsSectionId ? " active" : ""}`;
    tab.dataset.sectionId = section.id;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", String(section.id === activeAnalyticsSectionId));
    tab.append(
      createElement("span", "analytics-section-name", section.headline || metricLabel(section.id)),
      createElement("span", "analytics-section-count", `${section.entries?.length || 0} metrics`),
    );
    analyticsSectionTabsEl.appendChild(tab);
  }
}

function renderAnalytics() {
  analyticsContent.innerHTML = "";
  analyticsSectionTabsEl.innerHTML = "";
  const state = analyticsByWallet[activeWalletId];
  const wallet = walletStatus(activeWalletId);
  analyticsHeading.textContent = `${activeWalletId} analytics`;
  if (analyticsLoading) {
    analyticsStatus.textContent = `Loading ${activeWalletId} analytics…`;
    analyticsContent.appendChild(createElement("div", "dashboard-empty", "Loading portfolio analytics…"));
    return;
  }
  if (!state?.analytics) {
    analyticsStatus.textContent = state?.error || wallet.detail || "Analytics not generated yet.";
    const empty = document.createElement("div");
    empty.className = "dashboard-empty";
    empty.append(
      createElement("h4", "", `${activeWalletId} analytics are unavailable`),
      createElement("p", "", "Generate this wallet's dedicated output JSON to populate its portfolio-manager dashboard."),
    );
    analyticsContent.appendChild(empty);
    return;
  }
  const analytics = state.analytics;
  analyticsStatus.textContent = `Data period: ${formatDate(analytics.initial_date)} – ${formatDate(analytics.last_date)}. Updated ${formatDateTime(state.updated_at)}.`;
  const sections = Array.isArray(state.sections) ? state.sections : [];
  if (!sections.length) {
    analyticsContent.appendChild(createElement("div", "dashboard-empty", "Analytics section definitions are unavailable."));
    return;
  }
  renderAnalyticsSectionTabs(sections);
  const activeSection = sections.find((section) => section.id === activeAnalyticsSectionId);
  if (!activeSection) return;
  switch (activeSection.id) {
    case "portfolio_performance":
      addOverview(analytics);
      break;
    case "time_series_and_trends":
      addTemporalAnalytics(analytics);
      break;
    case "drawdown_risk":
      addDrawdownRisk(analytics);
      break;
    case "market_risk":
      addMarketRisk(analytics);
      break;
    case "risk_adjusted_performance":
      addRiskAdjustedPerformance(analytics);
      break;
    case "benchmark_comparison":
      addBenchmarkComparison(analytics);
      break;
    case "holdings_and_allocation":
      addHoldingsAndAllocation(analytics, state.presentation);
      break;
    case "portfolio_changes":
      addPortfolioChanges(analytics);
      break;
    case "closed_trade_performance":
      addTradePerformance(analytics, "closed");
      break;
    case "open_position_performance":
      addTradePerformance(analytics, "opened");
      break;
    default:
      analyticsContent.appendChild(createSection(activeSection.headline || metricLabel(activeSection.id), activeSection.description || ""));
      break;
  }
  addSourceMetrics(activeSection, analytics);
}

function formatDateTime(value) {
  if (!value) return "Not available";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

async function loadAnalytics(force = false) {
  if (analyticsLoading || (!force && analyticsByWallet[activeWalletId]?.analytics)) {
    renderAnalytics();
    return;
  }
  analyticsLoading = true;
  renderAnalytics();
  try {
    const response = await fetch(`/wallets/${encodeURIComponent(activeWalletId)}/analytics`);
    const payload = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(payload.detail || "Analytics are unavailable.");
    }
    analyticsByWallet[activeWalletId] = payload;
    await refreshWalletCatalog();
  } catch (error) {
    analyticsByWallet[activeWalletId] = { error: error.message };
  } finally {
    analyticsLoading = false;
    renderAnalytics();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = messageInput.value.trim();
  if (!content || busy) return;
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

modelSelect.addEventListener("change", () => {
  if (sessionId || busy) {
    renderModelSelector();
    return;
  }
  const nextModelId = modelSelect.value;
  if (modelCatalog.some((model) => model.id === nextModelId)) {
    selectedModelId = nextModelId;
    saveLocalState();
    statusText.textContent = `${modelLabel(selectedModelId)} will be preferred for the new conversation.`;
    renderModelSelector();
  }
});

newChatButton.addEventListener("click", () => {
  if (busy) return;
  sessionId = "";
  messages = [];
  saveLocalState();
  statusText.textContent = `Started a new ${activeWalletId} conversation.`;
  renderChat();
  renderSessionsList();
});

chatTab.addEventListener("click", () => setView("chat"));
analyticsTab.addEventListener("click", () => setView("analytics"));
pretradeTab.addEventListener("click", () => setView("pretrade"));
closeSessionButton.addEventListener("click", closeSession);
refreshSessionsButton.addEventListener("click", refreshSessions);
refreshAnalyticsButton.addEventListener("click", () => loadAnalytics(true));
analyticsSectionTabsEl.addEventListener("click", (event) => {
  const tab = event.target.closest(".analytics-section-tab");
  if (!tab || tab.dataset.sectionId === activeAnalyticsSectionId) return;
  activeAnalyticsSectionId = tab.dataset.sectionId;
  saveLocalState();
  renderAnalytics();
});
walletTabsEl.addEventListener("click", (event) => {
  const tab = event.target.closest(".wallet-tab");
  if (tab) selectWallet(tab.dataset.walletId);
});
sessionsListEl.addEventListener("click", (event) => {
  const item = event.target.closest(".session-item");
  if (item) loadSession(item.dataset.sessionId);
});

const pretradeWorkspace = window.createPreTradeWorkspace({
  content: pretradeContent,
  createElement,
  makeTable,
  formatNumber,
  formatPercent,
  readResponsePayload,
});

setView(activeView);
renderWalletTabs();
renderChat();
renderSessionsList();
refreshModelCatalog();
refreshWalletCatalog();
refreshSessions();
