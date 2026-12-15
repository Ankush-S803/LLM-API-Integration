"use strict";

const STORAGE_KEY = "byte.conversationId";
const REQUEST_TIMEOUT_MS = 90_000; // backend retries + timeouts fit inside this

const els = {
  messages: document.getElementById("messages"),
  empty: document.getElementById("empty"),
  form: document.getElementById("composer"),
  input: document.getElementById("input"),
  send: document.getElementById("send"),
  newChat: document.getElementById("new-chat"),
  memoryStatus: document.getElementById("memory-status"),
  memoryBody: document.getElementById("memory-body"),
};

let conversationId = localStorage.getItem(STORAGE_KEY);
let busy = false;

// ---------- rendering ----------

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Tiny, safe Markdown subset: fenced code, inline code, bold, italics, paragraphs.
function renderMarkdown(text) {
  const parts = text.split(/```(\w*)\n?([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 3 === 0) {
      html += parts[i]
        .split(/\n{2,}/)
        .filter((p) => p.trim())
        .map((p) => {
          let s = escapeHtml(p.trim());
          s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
          s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
          s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
          return `<p>${s.replace(/\n/g, "<br>")}</p>`;
        })
        .join("");
    } else if (i % 3 === 2) {
      html += `<pre><code>${escapeHtml(parts[i].replace(/\n$/, ""))}</code></pre>`;
    }
  }
  return html;
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function addMessage(role, content) {
  els.empty.hidden = true;
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  if (role === "assistant") div.innerHTML = renderMarkdown(content);
  else div.textContent = content;
  els.messages.appendChild(div);
  scrollToBottom();
  return div;
}

function addTyping() {
  const div = document.createElement("div");
  div.className = "typing";
  div.innerHTML = "Byte is thinking<span>.</span><span>.</span><span>.</span>";
  els.messages.appendChild(div);
  scrollToBottom();
  return div;
}

function addError(message, retry) {
  const div = document.createElement("div");
  div.className = "msg error";
  div.setAttribute("role", "alert");
  const text = document.createElement("span");
  text.textContent = message;
  div.appendChild(text);
  if (retry) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Retry";
    btn.addEventListener("click", () => {
      div.remove();
      retry();
    });
    div.appendChild(btn);
  }
  els.messages.appendChild(div);
  scrollToBottom();
}

function updateMemory(ctx) {
  if (!ctx) {
    els.memoryStatus.textContent = "no messages yet";
    els.memoryBody.innerHTML = "";
    return;
  }
  const folded = ctx.summarized_messages + ctx.dropped_messages;
  els.memoryStatus.textContent =
    `${ctx.messages_in_window}/${ctx.window_size} recent messages kept verbatim` +
    (folded ? ` · ${folded} older ${ctx.strategy === "summarize" ? "summarised" : "dropped"}` : "") +
    ` · strategy: ${ctx.strategy}`;
  els.memoryBody.innerHTML = "";
  const body = document.createElement("div");
  body.className = "memory-body-text";
  body.textContent = ctx.summary
    ? `Running summary sent with each request:\n${ctx.summary}`
    : "No summary yet — the whole conversation still fits in the window.";
  els.memoryBody.appendChild(body);
}

function setBusy(value) {
  busy = value;
  els.send.disabled = value;
  els.input.disabled = value;
  if (!value) els.input.focus();
}

// ---------- API ----------

async function postChat(message) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, conversation_id: conversationId }),
      signal: controller.signal,
    });
    let data = null;
    try {
      data = await res.json();
    } catch {
      /* non-JSON body, handled below */
    }
    if (!res.ok) {
      throw new Error(data?.error?.message || `The server returned an error (${res.status}). Please try again.`);
    }
    if (!data || typeof data.reply !== "string") {
      throw new Error("The server sent an unexpected response. Please try again.");
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The request timed out. Please try again.");
    if (err instanceof TypeError) throw new Error("Can't reach the server. Is it running?");
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function send(message) {
  if (busy) return;
  setBusy(true);
  const typing = addTyping();
  try {
    const data = await postChat(message);
    conversationId = data.conversation_id;
    localStorage.setItem(STORAGE_KEY, conversationId);
    typing.remove();
    addMessage("assistant", data.reply);
    updateMemory(data.context);
  } catch (err) {
    typing.remove();
    addError(err.message, () => send(message));
  } finally {
    setBusy(false);
  }
}

async function restoreConversation() {
  if (!conversationId) return;
  try {
    const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`);
    if (!res.ok) throw new Error("gone");
    const data = await res.json();
    data.messages.forEach((m) => addMessage(m.role, m.content));
    updateMemory(data.messages.length ? data.context : null);
  } catch {
    // Server restarted or conversation expired — start fresh.
    conversationId = null;
    localStorage.removeItem(STORAGE_KEY);
  }
}

// ---------- events ----------

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const message = els.input.value.trim();
  if (!message || busy) return;
  els.input.value = "";
  autoGrow();
  addMessage("user", message);
  send(message);
});

els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});

function autoGrow() {
  els.input.style.height = "auto";
  els.input.style.height = `${els.input.scrollHeight}px`;
}
els.input.addEventListener("input", autoGrow);

els.newChat.addEventListener("click", async () => {
  if (busy) return;
  if (conversationId) {
    fetch(`/api/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" }).catch(() => {});
  }
  conversationId = null;
  localStorage.removeItem(STORAGE_KEY);
  els.messages.querySelectorAll(".msg, .typing").forEach((n) => n.remove());
  els.empty.hidden = false;
  updateMemory(null);
  els.input.focus();
});

restoreConversation();
els.input.focus();
