const orb = document.querySelector("#orb");
const stateLabel = document.querySelector("#state-label");
const transcript = document.querySelector("#transcript");
const form = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message");
const connection = document.querySelector("#connection");
const toolList = document.querySelector("#tools");
const reminderList = document.querySelector("#reminders");
const imageList = document.querySelector("#images");
const messageCount = document.querySelector("#message-count");
const reminderCount = document.querySelector("#reminder-count");
const messages = [];
const activeTools = new Map();
let socket;
let partialAssistantText = "";

function setState(state) {
  orb.dataset.state = state;
  stateLabel.textContent = state.replaceAll("_", " ").toUpperCase();
}

function renderTranscript() {
  transcript.replaceChildren();
  if (!messages.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Messages will appear here.";
    transcript.append(empty);
  }
  for (const item of messages.slice(-100)) {
    const bubble = document.createElement("div");
    bubble.className = `message ${item.role === "user" ? "user" : "assistant"}`;
    bubble.textContent = item.text;
    transcript.append(bubble);
  }
  if (partialAssistantText) {
    const bubble = document.createElement("div");
    bubble.className = "message assistant";
    bubble.textContent = partialAssistantText;
    transcript.append(bubble);
  }
  messageCount.textContent = String(messages.length + (partialAssistantText ? 1 : 0));
  transcript.scrollTop = transcript.scrollHeight;
}

function renderTools() {
  toolList.replaceChildren();
  if (!activeTools.size) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "No active tools";
    toolList.append(empty);
    return;
  }
  for (const [name, detail] of activeTools) {
    const item = document.createElement("li");
    item.textContent = name.replaceAll("_", " ");
    const safety = document.createElement("small");
    safety.textContent = detail.safety || "running";
    item.append(safety);
    toolList.append(item);
  }
}

function renderReminders(items = []) {
  reminderList.replaceChildren();
  const active = items.filter((reminder) => !reminder.completed);
  reminderCount.textContent = String(active.length);
  if (!active.length) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "No reminders";
    reminderList.append(empty);
    return;
  }
  for (const reminder of active) {
    const item = document.createElement("li");
    item.textContent = reminder.text;
    const date = document.createElement("small");
    date.textContent = new Date(reminder.due_at).toLocaleString();
    item.append(date);
    reminderList.append(item);
  }
}

function renderImages(items = []) {
  imageList.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Generated images will appear here.";
    imageList.append(empty);
    return;
  }
  for (const image of items) {
    const card = document.createElement("a");
    card.className = "image-card";
    card.href = image.url;
    card.target = "_blank";
    card.rel = "noreferrer";
    const preview = document.createElement("img");
    preview.src = image.url;
    preview.alt = image.name;
    const label = document.createElement("small");
    label.textContent = image.name;
    card.append(preview, label);
    imageList.append(card);
  }
}

async function loadSnapshot() {
  const response = await fetch("/api/state");
  if (!response.ok) return;
  const data = await response.json();
  setState(data.state);
  messages.splice(0, messages.length, ...data.transcript);
  renderTranscript();
  for (const tool of data.active_tools) activeTools.set(tool.name, tool);
  renderTools();
  renderReminders(data.reminders);
  renderImages(data.images);
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${scheme}//${location.host}/ws`);
  socket.addEventListener("open", () => {
    connection.classList.add("connected");
    connection.lastChild.textContent = " Connected";
  });
  socket.addEventListener("close", () => {
    connection.classList.remove("connected");
    connection.lastChild.textContent = " Reconnecting";
    setTimeout(connect, 1500);
  });
  socket.addEventListener("message", async ({ data }) => {
    const packet = JSON.parse(data);
    if (packet.type === "snapshot") {
      setState(packet.data.state);
      messages.splice(0, messages.length, ...packet.data.transcript);
      partialAssistantText = "";
      renderTranscript();
      activeTools.clear();
      for (const tool of packet.data.active_tools) activeTools.set(tool.name, tool);
      renderTools();
      renderReminders(packet.data.reminders);
      renderImages(packet.data.images);
      return;
    }
    if (packet.type === "images") {
      renderImages(packet.images);
      return;
    }
    if (packet.type === "reminders") {
      renderReminders(packet.reminders);
      return;
    }
    if (packet.type === "error") {
      addMessage("assistant", packet.message);
      return;
    }
    const event = packet.event;
    if (!event) return;
    if (event.kind === "state") setState(event.payload.state);
    if (event.kind === "transcript") {
      if (event.payload.role === "assistant") partialAssistantText = "";
      messages.push(event.payload);
      renderTranscript();
    }
    if (event.kind === "assistant_delta") {
      partialAssistantText += event.payload.text;
      renderTranscript();
    }
    if (event.kind === "tool_started") {
      activeTools.set(event.payload.name, event.payload);
      renderTools();
    }
    if (event.kind === "tool_finished" || event.kind === "tool_failed") {
      activeTools.delete(event.payload.name);
      renderTools();
    }
    if (event.kind === "reminder_due") {
      addMessage("assistant", `Reminder: ${event.payload.text}`);
      const reminders = await fetch("/api/reminders").then((response) => response.json());
      renderReminders(reminders);
    }
    if (event.kind === "confirmation_required") {
      const { request_id, name, description, arguments: args } = event.payload;
      const approved = window.confirm(
        `Allow ${name}?\n${description}\n\n${JSON.stringify(args, null, 2)}`
      );
      socket.send(JSON.stringify({ type: "confirmation", request_id, approved }));
    }
    if (event.kind === "ui_error") addMessage("assistant", event.payload.message);
  });
}

function addMessage(role, text) {
  messages.push({ role, text });
  renderTranscript();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = messageInput.value.trim();
  if (!text || !socket || socket.readyState !== WebSocket.OPEN) return;
  socket.send(JSON.stringify({ type: "message", text }));
  messageInput.value = "";
});

loadSnapshot().catch(() => addMessage("assistant", "HUD state could not load."));
connect();
