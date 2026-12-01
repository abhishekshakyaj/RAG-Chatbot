/**
 * Chat-with-PDF — Neo-Brutalist Frontend Application
 *
 * Features:
 * - High-contrast Neo-Brutalist UI matching user's portfolio aesthetic
 * - Light & Dark theme toggle with persistence
 * - Document management (upload, list, delete, filter)
 * - Server-Sent Events (SSE) streaming chat
 * - Inline badge citations: [Source: file, page N] -> styled pill
 * - Source cards with filename, page number, similarity score & preview
 * - Comprehensive markdown rendering via marked.js
 * - Debug panel showing latency and retrieval metrics
 */

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  conversationId: null,
  documents: [],
  selectedDocIds: [],   // for filtering questions to specific docs
  isLoading: false,
  debugMode: false,
  streamingEl: null,
};

// ── DOM refs ─────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const msgEl      = $('messages');
const qEl        = $('q');
const sendBtn    = $('send');
const dotEl      = $('status-dot');
const statusEl   = $('status-text');
const docList    = $('doc-list');
const dropZone   = $('drop-zone');
const filterBar  = $('filter-bar');
const filterLabel = $('filter-label');
const docCounter = $('doc-counter');

// ── Theme Management ──────────────────────────────────────────────────────────
function initTheme() {
  const saved = localStorage.getItem('rag_portfolio_theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
  const icon = $('theme-icon');
  if (icon) icon.textContent = saved === 'light' ? '🌙' : '☀️';
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') || 'light';
  const next = current === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('rag_portfolio_theme', next);
  const icon = $('theme-icon');
  if (icon) icon.textContent = next === 'light' ? '🌙' : '☀️';
}

// ── Marked.js configuration ──────────────────────────────────────────────────
if (typeof marked !== 'undefined') {
  marked.setOptions({
    breaks: true,
    gfm: true,
  });
}

function renderMarkdown(text) {
  if (!text) return '';
  // Transform [Source: filename, page N] into sleek Neo-Brutalist inline badges
  const withCitations = text.replace(
    /\[Source:\s*([^,\]]+)(?:,\s*page\s*(\d+))?\]/gi,
    (match, file, page) => {
      const pageText = page ? ` · P.${page}` : '';
      return `<span class="citation-badge" title="Source: ${escHtml(file)}${pageText}">📄 ${escHtml(file)}${pageText}</span>`;
    }
  );
  if (typeof marked !== 'undefined') {
    return marked.parse(withCitations);
  }
  return withCitations.replace(/</g, '&lt;').replace(/\n/g, '<br>');
}

// ── Toast notifications ───────────────────────────────────────────────────────
function toast(message, type = 'info', duration = 3500) {
  const icons = {
    success: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>`,
    error:   `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
    info:    `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><circle cx="12" cy="16" r="1" fill="currentColor"/></svg>`,
  };
  const container = $('toast-container');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `${icons[type] || icons.info}<span>${escHtml(message)}</span>`;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(-6px)';
    el.style.transition = 'all 0.2s ease';
    setTimeout(() => el.remove(), 200);
  }, duration);
}

// ── Document management ───────────────────────────────────────────────────────
function getFileIcon(filename) {
  const ext = (filename || '').split('.').pop().toLowerCase();
  if (ext === 'pdf') {
    return `<div class="doc-icon-box" style="border-color:#EF4444; color:#EF4444;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><path d="M9 15h1a2 2 0 0 0 2-2v-1a2 2 0 0 0-2-2H9v5z"/></svg></div>`;
  }
  if (ext === 'docx') {
    return `<div class="doc-icon-box" style="border-color:#3B82F6; color:#3B82F6;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg></div>`;
  }
  return `<div class="doc-icon-box" style="border-color:#10B981; color:#10B981;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg></div>`;
}

async function loadDocuments() {
  try {
    const res = await fetch('/documents');
    const data = await res.json();
    state.documents = data.data || [];
    renderDocList();
    updateChatStatus();
  } catch (e) {
    console.error('Failed to load documents:', e);
  }
}

function renderDocList() {
  const docs = state.documents;
  if (docCounter) {
    docCounter.textContent = `${docs.length} doc${docs.length !== 1 ? 's' : ''}`;
  }

  if (!docs.length) {
    docList.innerHTML = `
      <div class="empty-docs">
        <div class="empty-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
          </svg>
        </div>
        <p><strong>NO DOCUMENTS YET</strong><br>Drop your files below to start.</p>
      </div>`;
    return;
  }

  docList.innerHTML = docs.map(d => {
    const isSelected = state.selectedDocIds.includes(d.document_id);
    const pages = d.pages > 0 ? `${d.pages} p` : '';
    return `
      <div class="doc-item ${isSelected ? 'selected' : ''}" id="doc-${d.document_id}"
           onclick="toggleDocFilter('${d.document_id}', '${escHtml(d.filename)}')">
        ${getFileIcon(d.filename)}
        <div class="doc-info">
          <div class="doc-title" title="${escHtml(d.filename)}">${escHtml(d.filename)}</div>
          <div class="doc-meta">
            ${pages ? `<span class="doc-pill">${pages}</span>` : ''}
            <span class="doc-pill">${d.chunks} chunks</span>
          </div>
        </div>
        <button class="doc-delete" onclick="event.stopPropagation(); deleteDoc('${d.document_id}', '${escHtml(d.filename)}')" title="Delete document">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        </button>
      </div>`;
  }).join('');
}

function updateChatStatus() {
  const count = state.documents.length;
  const totalChunks = state.documents.reduce((s, d) => s + (d.chunks || 0), 0);

  if (!count) {
    dotEl.style.background = '#A1A1AA';
    dotEl.style.boxShadow = 'none';
    statusEl.textContent = 'Upload documents to begin';
    sendBtn.disabled = true;
  } else {
    dotEl.style.background = '#10B981';
    dotEl.style.boxShadow = '0 0 8px #10B981';
    const filterNote = state.selectedDocIds.length ? ` · ${state.selectedDocIds.length} filtered` : '';
    statusEl.textContent = `${count} doc${count !== 1 ? 's' : ''} · ${totalChunks} chunks${filterNote}`;
    sendBtn.disabled = false;
  }
}

function escHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toggleDocFilter(docId, filename) {
  const idx = state.selectedDocIds.indexOf(docId);
  if (idx === -1) {
    state.selectedDocIds.push(docId);
    toast(`Filtering by: ${filename}`, 'info');
  } else {
    state.selectedDocIds.splice(idx, 1);
  }
  renderDocList();
  updateFilterBar();
  updateChatStatus();
}

function updateFilterBar() {
  if (state.selectedDocIds.length > 0) {
    filterBar.classList.add('visible');
    const selectedNames = state.documents
      .filter(d => state.selectedDocIds.includes(d.document_id))
      .map(d => d.filename)
      .join(', ');
    filterLabel.textContent = `Filtering: ${selectedNames}`;
  } else {
    filterBar.classList.remove('visible');
  }
}

async function deleteDoc(docId, filename) {
  if (!confirm(`Delete "${filename}" from your knowledge base?`)) return;
  try {
    const res = await fetch(`/documents/${docId}`, { method: 'DELETE' });
    if (!res.ok) throw new Error('Deletion failed');
    state.selectedDocIds = state.selectedDocIds.filter(id => id !== docId);
    toast(`Deleted "${filename}"`, 'success');
    await loadDocuments();
    updateFilterBar();
  } catch (e) {
    toast(`Failed to delete: ${e.message}`, 'error');
  }
}

async function clearAllDocuments() {
  if (!state.documents.length) return;
  if (!confirm(`Delete ALL ${state.documents.length} document(s)? This cannot be undone.`)) return;

  for (const d of [...state.documents]) {
    try {
      await fetch(`/documents/${d.document_id}`, { method: 'DELETE' });
    } catch (_) {}
  }
  state.selectedDocIds = [];
  toast('All documents removed', 'info');
  await loadDocuments();
  updateFilterBar();
}

// ── File upload ───────────────────────────────────────────────────────────────
async function uploadFiles(files) {
  if (!files || !files.length) return;

  const progressBar = document.querySelector('.progress-bar-fill');
  const progressLabel = document.querySelector('.progress-label');
  const progressWrap = document.querySelector('.upload-progress');

  progressWrap.classList.add('active');
  progressBar.style.width = '0%';

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const pct = Math.round(((i) / files.length) * 100);
    progressBar.style.width = `${pct}%`;
    progressLabel.textContent = `Indexing ${file.name}…`;

    const fd = new FormData();
    fd.append('file', file);

    try {
      const res = await fetch('/upload', { method: 'POST', body: fd });
      const data = await res.json();

      if (!res.ok) {
        toast(`${file.name}: ${data.detail || 'Upload failed'}`, 'error');
        continue;
      }

      const r = data.data;
      if (r.duplicate) {
        toast(`"${r.filename}" already indexed`, 'info');
      } else {
        toast(`"${r.filename}" indexed — ${r.chunks} chunks, ${r.pages} page${r.pages !== 1 ? 's' : ''}`, 'success');
        addSystemMessage(`INDEXED: "${r.filename}" · ${r.chunks} chunks from ${r.pages} page(s)`);
      }
    } catch (e) {
      toast(`${file.name}: ${e.message}`, 'error');
    }
  }

  progressBar.style.width = '100%';
  progressLabel.textContent = 'Ready!';
  setTimeout(() => progressWrap.classList.remove('active'), 1200);

  await loadDocuments();
}

// ── Chat messages ─────────────────────────────────────────────────────────────
function removeWelcome() {
  const w = msgEl.querySelector('.welcome-screen');
  if (w) w.remove();
}

function addSystemMessage(text) {
  removeWelcome();
  const div = document.createElement('div');
  div.className = 'bubble system';
  div.textContent = text;
  msgEl.appendChild(div);
  scrollToBottom();
}

function addUserMessage(text) {
  removeWelcome();
  const group = document.createElement('div');
  group.className = 'msg-group user';
  group.innerHTML = `<div class="bubble user">${escHtml(text)}</div>`;
  msgEl.appendChild(group);
  scrollToBottom();
}

function addAssistantPlaceholder() {
  removeWelcome();
  const group = document.createElement('div');
  group.className = 'msg-group assistant';
  group.innerHTML = `
    <div class="bubble assistant" id="thinking-bubble">
      <div class="thinking">
        <span class="thinking-label">RETRIEVING & GENERATING</span>
        <span class="thinking-dot"></span>
        <span class="thinking-dot"></span>
        <span class="thinking-dot"></span>
      </div>
    </div>`;
  msgEl.appendChild(group);
  scrollToBottom();
  return group.querySelector('#thinking-bubble');
}

function buildSourcesHTML(sources) {
  return '';
}

function buildDebugHTML(debug) {
  if (!debug) return '';
  const latency = debug.latency_ms || {};
  const fmtMs = (v) => v != null ? `${Number(v).toFixed(0)}ms` : '—';
  const rewritten = debug.query_was_rewritten
    ? `<em>${escHtml(debug.rewritten_query)}</em>`
    : `<span style="color:var(--text-dim)">not rewritten</span>`;

  return `
    <div class="debug-panel">
      <div class="debug-header" onclick="this.nextElementSibling.classList.toggle('open')">
        <span>🔬 PIPELINE DEBUG METRICS</span>
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="6 9 12 15 18 9"/></svg>
      </div>
      <div class="debug-body">
        <div class="debug-grid">
          <div class="debug-item">
            <div class="debug-key">Original Query</div>
            <div class="debug-val">${escHtml(debug.original_query)}</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">Rewritten Query</div>
            <div class="debug-val">${rewritten}</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">Retrieved Candidates</div>
            <div class="debug-val accent">${debug.retrieved_chunks} chunks</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">Final Top Context</div>
            <div class="debug-val accent">${debug.final_chunks} chunks</div>
          </div>
        </div>
        <hr class="debug-divider">
        <div class="debug-grid">
          <div class="debug-item">
            <div class="debug-key">Query Rewrite</div>
            <div class="debug-val">${fmtMs(latency.query_rewrite)}</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">FAISS Search</div>
            <div class="debug-val">${fmtMs(latency.similarity_search)}</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">Rerank & Dedup</div>
            <div class="debug-val">${fmtMs(latency.reranking)}</div>
          </div>
          <div class="debug-item">
            <div class="debug-key">Generation</div>
            <div class="debug-val">${fmtMs(latency.generation)}</div>
          </div>
        </div>
      </div>
    </div>`;
}

function scrollToBottom() {
  msgEl.scrollTop = msgEl.scrollHeight;
}

// ── SSE Streaming Chat ────────────────────────────────────────────────────────
async function sendStreamingChat(message) {
  const bubble = addAssistantPlaceholder();
  let fullAnswer = '';
  let sources = [];
  let debug = null;
  let hasStarted = false;

  const body = {
    message,
    conversation_id: state.conversationId,
    document_ids: state.selectedDocIds.length ? state.selectedDocIds : null,
    debug: state.debugMode,
  };

  try {
    const response = await fetch('/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      let errDetail = 'Request failed';
      try {
        const errJson = await response.json();
        errDetail = errJson.detail || errDetail;
      } catch (_) {}
      bubble.className = 'bubble assistant error';
      bubble.textContent = `Error: ${errDetail}`;
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // keep partial line

      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const raw = line.slice(5).trim();
        if (!raw) continue;

        try {
          const evt = JSON.parse(raw);

          if (evt.type === 'sources') {
            sources = evt.data || [];
          } else if (evt.type === 'token') {
            if (!hasStarted) {
              bubble.innerHTML = '';
              bubble.id = '';
              hasStarted = true;
            }
            fullAnswer += evt.data;
            bubble.innerHTML = renderMarkdown(fullAnswer);
            scrollToBottom();
          } else if (evt.type === 'done') {
            state.conversationId = evt.conversation_id;
            if (evt.debug_info) debug = evt.debug_info;
          } else if (evt.type === 'error') {
            bubble.className = 'bubble assistant error';
            bubble.textContent = `Error: ${evt.data}`;
            return;
          }
        } catch (parseErr) {
          console.warn('Could not parse SSE line:', raw, parseErr);
        }
      }
    }

    const debugHTML = buildDebugHTML(debug);
    bubble.innerHTML = renderMarkdown(fullAnswer) + debugHTML;
    scrollToBottom();

  } catch (err) {
    bubble.className = 'bubble assistant error';
    bubble.textContent = `Network error: ${err.message}`;
  }
}

// ── Clear chat ────────────────────────────────────────────────────────────────
function clearChat() {
  state.conversationId = null;
  msgEl.innerHTML = '';
  msgEl.insertAdjacentHTML('beforeend', welcomeHTML());
}

function welcomeHTML() {
  return `
    <div class="welcome-screen">
      <div class="welcome-badge">WELCOME</div>
      <h2 class="welcome-title">CHAT WITH YOUR DOCUMENTS</h2>
      <div class="welcome-sub">AI + GROUNDED KNOWLEDGE RETRIEVAL · GEMINI & FAISS</div>
      <p class="welcome-desc">Upload PDFs, resumes, research papers, or docs to your knowledge base. Ask questions and get rich, structured, comprehensive answers with exact page citations.</p>
      <div class="welcome-chips-label">SUGGESTED QUESTIONS</div>
      <div class="welcome-chips">
        <span class="welcome-chip" onclick="useChip(this)">What are the key achievements and ratings?</span>
        <span class="welcome-chip" onclick="useChip(this)">Summarize technical skills & tech stack</span>
        <span class="welcome-chip" onclick="useChip(this)">List all projects and their descriptions</span>
        <span class="welcome-chip" onclick="useChip(this)">Provide a detailed overview of this document</span>
      </div>
    </div>`;
}

function useChip(el) {
  if (!state.documents.length) {
    toast('Upload a document first', 'info');
    return;
  }
  qEl.value = el.textContent.trim();
  qEl.dispatchEvent(new Event('input'));
  qEl.focus();
}

// ── Debug toggle ──────────────────────────────────────────────────────────────
function toggleDebug() {
  state.debugMode = !state.debugMode;
  const btn = $('debug-btn');
  btn.classList.toggle('active', state.debugMode);
  btn.textContent = state.debugMode ? '🔬 DEBUG ON' : '🔬 DEBUG';
  toast(`Debug metrics ${state.debugMode ? 'enabled' : 'disabled'}`, 'info', 2000);
}

// ── Input handling ────────────────────────────────────────────────────────────
qEl.addEventListener('input', () => {
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 160) + 'px';
});

qEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

sendBtn.addEventListener('click', async () => {
  const message = qEl.value.trim();
  if (!message || state.isLoading) return;

  qEl.value = '';
  qEl.style.height = 'auto';
  state.isLoading = true;
  sendBtn.disabled = true;

  addUserMessage(message);

  try {
    await sendStreamingChat(message);
  } finally {
    state.isLoading = false;
    sendBtn.disabled = !state.documents.length;
    qEl.focus();
  }
});

// ── Drag & drop ───────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag');
  uploadFiles([...e.dataTransfer.files]);
});
$('file-input').addEventListener('change', e => {
  uploadFiles([...e.target.files]);
  e.target.value = '';
});

// ── Init ──────────────────────────────────────────────────────────────────────
(async () => {
  initTheme();
  msgEl.innerHTML = welcomeHTML();
  await loadDocuments();
})();
