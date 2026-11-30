const chatWindow = document.getElementById("chat-window");
const emptyState = document.getElementById("empty-state");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");

let conversationId = null;

if (window.marked) {
  marked.setOptions({ breaks: true });
}

const ICON_BOT = `<svg viewBox="0 0 24 24" fill="none"><path d="M12 2L3 7v6c0 5 4 8.5 9 9 5-.5 9-4 9-9V7l-9-5z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M9 12l2 2 4-4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON_USER = `<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="8" r="3.4" stroke="currentColor" stroke-width="1.6"/><path d="M5 20c1.2-3.4 4-5 7-5s5.8 1.6 7 5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;
const ICON_FILE = `<svg viewBox="0 0 24 24" fill="none"><path d="M6 3h8l4 4v14H6V3z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M14 3v4h4" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>`;

/**
 * Extrait la ligne finale "Sources : x.txt, y.txt" produite par le prompt
 * pour l'afficher comme un bloc distinct plutôt que du texte brut mêlé
 * à la réponse.
 */
function extractSourcesLine(text) {
  const match = text.match(/\n?Sources\s*:\s*(.+)\s*$/i);
  if (!match) return { body: text, sources: null };

  const raw = match[1].trim();
  const body = text.slice(0, match.index).trim();

  if (/réponse générale/i.test(raw)) {
    return { body, sources: null };
  }

  const files = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  return { body, sources: files.length ? files : null };
}

function renderMarkdown(text) {
  if (window.marked && window.DOMPurify) {
    return DOMPurify.sanitize(marked.parse(text));
  }
  // Repli si les CDN n'ont pas pu charger : au moins échapper le HTML
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function hideEmptyState() {
  if (emptyState) emptyState.remove();
}

function formatTime() {
  return new Date().toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
}

function addMessage(role, text, { domain, usedContext, isError } = {}) {
  hideEmptyState();

  const row = document.createElement("div");
  row.className = `msg-row ${role === "user" ? "user" : "bot"}`;

  const avatar = document.createElement("div");
  avatar.className = `avatar ${role === "user" ? "user" : "bot"}`;
  avatar.innerHTML = role === "user" ? ICON_USER : ICON_BOT;

  const stack = document.createElement("div");
  stack.className = "msg-stack";

  const bubble = document.createElement("div");
  bubble.className = `msg${isError ? " error" : ""}`;

  if (role === "user" || isError) {
    bubble.textContent = text;
  } else {
    const { body, sources } = extractSourcesLine(text);
    bubble.innerHTML = renderMarkdown(body);

    if (sources) {
      const footer = document.createElement("div");
      footer.className = "sources-footer";

      const label = document.createElement("span");
      label.className = "sources-label";
      label.textContent = "Sources";
      footer.appendChild(label);

      sources.forEach((src) => {
        const pill = document.createElement("span");
        pill.className = "source-pill";
        pill.innerHTML = ICON_FILE;
        const name = document.createElement("span");
        name.textContent = src; // texte produit par le LLM : jamais injecté en HTML
        pill.appendChild(name);
        footer.appendChild(pill);
      });

      bubble.appendChild(footer);
    }
  }
  stack.appendChild(bubble);

  if (role !== "user") {
    const metaRow = document.createElement("div");
    metaRow.className = "meta-row";

    if (domain) {
      const domainBadge = document.createElement("span");
      domainBadge.className = "badge domain";
      domainBadge.textContent = domain === "general" ? "Général" : domain.replace("_", " ");
      metaRow.appendChild(domainBadge);
    }

    if (typeof usedContext === "boolean") {
      const contextBadge = document.createElement("span");
      contextBadge.className = `badge ${usedContext ? "context-yes" : "context-no"}`;
      contextBadge.textContent = usedContext ? "Sources documentaires" : "Réponse générale";
      metaRow.appendChild(contextBadge);
    }

    const time = document.createElement("span");
    time.className = "meta-time";
    time.textContent = formatTime();
    metaRow.appendChild(time);

    stack.appendChild(metaRow);
  }

  row.appendChild(avatar);
  row.appendChild(stack);
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function showTyping() {
  hideEmptyState();
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.id = "typing-row";

  const avatar = document.createElement("div");
  avatar.className = "avatar bot";
  avatar.innerHTML = ICON_BOT;

  const typing = document.createElement("div");
  typing.className = "typing";
  typing.innerHTML = "<span></span><span></span><span></span>";

  // Hébergement gratuit : le serveur peut être en veille, le 1er appel prend ~30-50 s.
  const slowHint = document.createElement("div");
  slowHint.className = "slow-hint";
  slowHint.textContent = "Le serveur de démo se réveille, cela peut prendre jusqu'à une minute…";
  slowHint.hidden = true;
  row._slowTimer = setTimeout(() => { slowHint.hidden = false; }, 6000);

  const col = document.createElement("div");
  col.className = "msg-stack";
  col.appendChild(typing);
  col.appendChild(slowHint);

  row.appendChild(avatar);
  row.appendChild(col);
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function hideTyping() {
  const row = document.getElementById("typing-row");
  if (row) {
    clearTimeout(row._slowTimer);
    row.remove();
  }
}

async function sendMessage(message) {
  addMessage("user", message);
  input.value = "";
  input.disabled = true;
  sendBtn.disabled = true;
  showTyping();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, conversation_id: conversationId }),
    });

    hideTyping();

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      let msg = err.detail || err.error || res.statusText;
      if (res.status === 429 && !err.detail) {
        msg = "Trop de questions en peu de temps — patientez une minute avant de réessayer.";
      }
      addMessage("bot", typeof msg === "string" ? msg : "Erreur inattendue.", { isError: true });
      return;
    }

    const data = await res.json();
    conversationId = data.conversation_id;

    addMessage("bot", data.answer, { domain: data.domain, usedContext: data.used_context });
  } catch (err) {
    hideTyping();
    addMessage("bot", "Erreur réseau, réessayez.", { isError: true });
  } finally {
    input.disabled = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  sendMessage(message);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => sendMessage(chip.dataset.q));
});