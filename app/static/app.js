const state = {
  task: "qa",
  papers: [],
  selectedPaperIds: new Set(),
  chatHistory: [],
  lastResult: null,
};

const MODE_INFO = {
  qa: {
    banner:
      "Ask & Chat (RAG Q&A): Retrieves the most relevant chunks from FAISS and answers with inline page citations.",
    placeholder: "Ask a question about the selected papers...",
    button: "Ask Assistant",
  },
  summarize: {
    banner:
      "Summarise: Generates a concise academic overview (problem, objectives, methods, datasets, findings, limitations).",
    placeholder: "Optional focus (e.g., focus on methodology and experimental results)...",
    button: "Generate Summary",
  },
  extract: {
    banner:
      "Extract Insights: Extracts structured fields while distinguishing Explicitly Stated facts from Model Inferred insights.",
    placeholder: "Optional focus for extraction (leave blank for full extraction)...",
    button: "Extract Information",
  },
  compare: {
    banner:
      "Compare Papers: Select 2 or more papers on the left to build a source-isolated comparison matrix and synthesis.",
    placeholder: "Optional comparison focus (e.g., compare datasets, metrics, and limitations)...",
    button: "Compare Selected Papers",
  },
};

const els = {
  dropZone: document.getElementById("dropZone"),
  pdfInput: document.getElementById("pdfInput"),
  uploadStatus: document.getElementById("uploadStatus"),
  paperCount: document.getElementById("paperCount"),
  paperList: document.getElementById("paperList"),
  selectAllBtn: document.getElementById("selectAllBtn"),
  selectNoneBtn: document.getElementById("selectNoneBtn"),
  groqKeyInput: document.getElementById("groqKeyInput"),
  serverKeyBadge: document.getElementById("serverKeyBadge"),
  modelSelect: document.getElementById("modelSelect"),
  topKRange: document.getElementById("topKRange"),
  topKValue: document.getElementById("topKValue"),
  tabs: document.querySelectorAll(".tab"),
  modeBanner: document.getElementById("modeBanner"),
  emptyState: document.getElementById("emptyState"),
  chatThread: document.getElementById("chatThread"),
  reportView: document.getElementById("reportView"),
  promptForm: document.getElementById("promptForm"),
  promptInput: document.getElementById("promptInput"),
  runBtn: document.getElementById("runBtn"),
  exportMdBtn: document.getElementById("exportMdBtn"),
  exportJsonBtn: document.getElementById("exportJsonBtn"),
  quickChips: document.getElementById("quickChips"),
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderSimpleMarkdown(mdText) {
  const escaped = escapeHtml(mdText);
  const lines = escaped.split("\n");
  const html = [];
  let inList = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      continue;
    }

    if (line.startsWith("#### ")) {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      html.push(`<h4>${formatInline(line.slice(5))}</h4>`);
    } else if (line.startsWith("### ")) {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      html.push(`<h3>${formatInline(line.slice(4))}</h3>`);
    } else if (line.startsWith("- ")) {
      if (!inList) {
        html.push("<ul>");
        inList = true;
      }
      html.push(`<li>${formatInline(line.slice(2))}</li>`);
    } else {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      html.push(`<p>${formatInline(line)}</p>`);
    }
  }
  if (inList) html.push("</ul>");
  return `<div class="markdown-body">${html.join("")}</div>`;
}

function formatInline(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function setUploadStatus(message, type = "") {
  if (!message) {
    els.uploadStatus.classList.add("hidden");
    els.uploadStatus.textContent = "";
    els.uploadStatus.className = "status-line hidden";
    return;
  }
  els.uploadStatus.textContent = message;
  els.uploadStatus.className = `status-line ${type}`.trim();
}

function updateModeUI() {
  const cfg = MODE_INFO[state.task];
  els.modeBanner.textContent = cfg.banner;
  els.promptInput.placeholder = cfg.placeholder;
  els.runBtn.textContent = cfg.button;

  els.tabs.forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.task === state.task);
  });

  if (state.task === "qa") {
    els.reportView.classList.add("hidden");
    if (state.chatHistory.length > 0) {
      els.emptyState.classList.add("hidden");
      els.chatThread.classList.remove("hidden");
    } else {
      els.chatThread.classList.add("hidden");
      els.emptyState.classList.remove("hidden");
    }
  } else {
    els.chatThread.classList.add("hidden");
    if (els.reportView.innerHTML.trim()) {
      els.emptyState.classList.add("hidden");
      els.reportView.classList.remove("hidden");
    } else {
      els.reportView.classList.add("hidden");
      els.emptyState.classList.remove("hidden");
    }
  }
}

function renderPaperList() {
  els.paperCount.textContent = String(state.papers.length);
  els.paperList.innerHTML = "";

  if (state.papers.length === 0) {
    const empty = document.createElement("li");
    empty.className = "helper-text";
    empty.textContent = "No papers indexed yet.";
    els.paperList.appendChild(empty);
    return;
  }

  for (const paper of state.papers) {
    const li = document.createElement("li");
    li.className = "paper-item";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedPaperIds.has(paper.paper_id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedPaperIds.add(paper.paper_id);
      else state.selectedPaperIds.delete(paper.paper_id);
    });

    const meta = document.createElement("div");
    meta.className = "paper-meta";
    meta.innerHTML = `
      <div class="paper-title">${escapeHtml(paper.title)}</div>
      <div class="paper-sub">${escapeHtml(paper.filename)} · ${paper.page_count}p · ${paper.chunk_count} chunks</div>
      ${
        paper.warnings && paper.warnings.length
          ? `<div class="paper-warn">⚠ ${escapeHtml(paper.warnings[0])}</div>`
          : ""
      }
    `;

    const delBtn = document.createElement("button");
    delBtn.className = "paper-delete";
    delBtn.type = "button";
    delBtn.title = "Remove paper";
    delBtn.textContent = "✕";
    delBtn.addEventListener("click", () => deletePaper(paper.paper_id));

    li.append(cb, meta, delBtn);
    els.paperList.appendChild(li);
  }
}

function renderMetaStrip(result) {
  const v = result.verification || {};
  const status = v.status || "partial";
  const citations = result.citations || [];
  const trace = result.trace || [];

  const citationsHtml = citations.length
    ? citations
        .map(
          (c, i) => `
      <div class="citation-item">
        <div class="citation-head">[${i + 1}] ${escapeHtml(c.paper_title)} — ${escapeHtml(
            c.filename
          )} (p. ${c.page})</div>
        <div class="citation-snippet">${escapeHtml(c.snippet)}</div>
      </div>`
        )
        .join("")
    : `<div class="citation-snippet">No citations available.</div>`;

  const traceHtml = trace
    .map(
      (step) => `
      <li class="trace-item">
        <span class="trace-node">${escapeHtml(step.node)}</span>
        <span>[${escapeHtml(step.status)}] ${escapeHtml(step.detail)}</span>
      </li>`
    )
    .join("");

  return `
    <div class="meta-strip">
      <div class="verify-pill ${escapeHtml(status)}">
        <span>Grounding: <strong>${escapeHtml(status)}</strong></span>
        <span>· ${escapeHtml(v.note || "")}</span>
      </div>
      <details class="details-box">
        <summary>Retrieved Source Citations (${citations.length})</summary>
        ${citationsHtml}
      </details>
      <details class="details-box">
        <summary>LangGraph Execution Trace (${trace.length} steps)</summary>
        <ul class="trace-list">${traceHtml}</ul>
      </details>
    </div>
  `;
}

function renderStructuredOutput(structured, fallbackAnswer) {
  if (!structured) {
    return renderSimpleMarkdown(fallbackAnswer);
  }

  if (structured.type === "extraction") {
    const explicit = structured.explicitly_stated || {};
    const inferred = structured.model_inferred || {};
    const fields = [
      "research_problem",
      "objectives",
      "methodology",
      "dataset",
      "results",
      "limitations",
      "future_work",
    ];
    const cards = fields
      .map((field) => {
        const label = field.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
        return `
          <div class="extract-card">
            <h4>${escapeHtml(label)}</h4>
            <div class="extract-label explicit">Explicitly Stated</div>
            <div>${escapeHtml(explicit[field] || "Not explicitly stated in retrieved excerpts.")}</div>
            <div class="extract-label inferred">Model Inferred</div>
            <div>${escapeHtml(inferred[field] || "No additional inference.")}</div>
          </div>
        `;
      })
      .join("");
    return `
      <h3>Structured Information Extraction</h3>
      <div class="extraction-grid">${cards}</div>
    `;
  }

  if (structured.type === "comparison") {
    const papers = structured.papers || [];
    const dims = structured.dimensions || [];
    const matrix = structured.matrix || {};

    const headerCells = papers
      .map((p) => `<th>${escapeHtml(p.paper_title)}</th>`)
      .join("");

    const rows = dims
      .map((dim) => {
        const dimLabel = dim.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
        const rowData = matrix[dim] || {};
        const cells = papers
          .map((p) => {
            const val = rowData[p.paper_id] || rowData[p.paper_title] || "Not specified";
            return `<td>${escapeHtml(val)}</td>`;
          })
          .join("");
        return `<tr><th>${escapeHtml(dimLabel)}</th>${cells}</tr>`;
      })
      .join("");

    const sims = (structured.key_similarities || [])
      .map((s) => `<li>${escapeHtml(s)}</li>`)
      .join("");
    const diffs = (structured.key_differences || [])
      .map((d) => `<li>${escapeHtml(d)}</li>`)
      .join("");

    return `
      <h3>Multi-Paper Comparison Matrix</h3>
      <div class="structured-table-wrap">
        <table class="structured-table">
          <thead><tr><th>Dimension</th>${headerCells}</tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      ${
        structured.synthesis
          ? `<div class="markdown-body"><h3>Comparative Synthesis</h3><p>${escapeHtml(
              structured.synthesis
            )}</p></div>`
          : ""
      }
      ${
        sims
          ? `<div class="markdown-body"><h4>Key Similarities</h4><ul>${sims}</ul></div>`
          : ""
      }
      ${
        diffs
          ? `<div class="markdown-body"><h4>Key Differences</h4><ul>${diffs}</ul></div>`
          : ""
      }
    `;
  }

  return renderSimpleMarkdown(fallbackAnswer);
}

async function fetchHealth() {
  const res = await fetch("/api/health");
  if (!res.ok) return;
  const data = await res.json();
  if (data.groq_api_key_configured) {
    els.serverKeyBadge.classList.remove("hidden");
  }
  els.modelSelect.innerHTML = "";
  for (const model of data.available_models || []) {
    const opt = document.createElement("option");
    opt.value = model;
    opt.textContent = model;
    if (model === data.default_model) opt.selected = true;
    els.modelSelect.appendChild(opt);
  }
}

async function fetchPapers() {
  const res = await fetch("/api/papers");
  if (!res.ok) return;
  const data = await res.json();
  state.papers = data.papers || [];
  const currentIds = new Set(state.papers.map((p) => p.paper_id));
  for (const id of Array.from(state.selectedPaperIds)) {
    if (!currentIds.has(id)) state.selectedPaperIds.delete(id);
  }
  if (state.selectedPaperIds.size === 0) {
    state.papers.forEach((p) => state.selectedPaperIds.add(p.paper_id));
  }
  renderPaperList();
}

async function uploadFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }

  setUploadStatus(`Processing & indexing ${fileList.length} PDF(s) into FAISS...`);
  try {
    const res = await fetch("/api/papers/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      setUploadStatus(data.detail || "Upload failed.", "error");
      return;
    }
    const uploaded = data.uploaded || [];
    uploaded.forEach((p) => state.selectedPaperIds.add(p.paper_id));
    await fetchPapers();

    if (data.errors && data.errors.length > 0) {
      setUploadStatus(
        `Indexed ${uploaded.length} file(s); ${data.errors.length} failed: ${data.errors[0].error}`,
        "error"
      );
    } else {
      setUploadStatus(`Indexed ${uploaded.length} PDF(s) into FAISS.`, "success");
    }
  } catch (err) {
    setUploadStatus(`Upload failed: ${err.message}`, "error");
  }
}

async function deletePaper(paperId) {
  const res = await fetch(`/api/papers/${encodeURIComponent(paperId)}`, { method: "DELETE" });
  if (res.ok) {
    state.selectedPaperIds.delete(paperId);
    await fetchPapers();
  }
}

async function runWorkflow(event) {
  if (event) event.preventDefault();
  const query = els.promptInput.value.trim();
  const selectedIds = Array.from(state.selectedPaperIds);

  if (state.task === "qa" && !query) {
    alert("Please enter a question.");
    return;
  }

  els.runBtn.disabled = true;
  els.runBtn.textContent = "Running LangGraph...";

  if (state.task === "qa") {
    els.emptyState.classList.add("hidden");
    els.chatThread.classList.remove("hidden");
    const userCard = document.createElement("div");
    userCard.className = "message-card user";
    userCard.innerHTML = `<div class="message-role">You</div><div>${escapeHtml(query)}</div>`;
    els.chatThread.appendChild(userCard);
    els.promptInput.value = "";
  } else {
    els.emptyState.classList.add("hidden");
    els.reportView.classList.remove("hidden");
    els.reportView.innerHTML = `<div class="report-card">Running LangGraph workflow with FAISS + Groq Llama...</div>`;
  }

  try {
    const res = await fetch("/api/workflow/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task: state.task,
        query,
        paper_ids: selectedIds,
        chat_history: state.task === "qa" ? state.chatHistory : [],
        top_k: Number(els.topKRange.value || 6),
        groq_api_key: els.groqKeyInput.value.trim() || null,
        model: els.modelSelect.value || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Workflow failed.");
    }

    state.lastResult = data;
    els.exportMdBtn.disabled = false;
    els.exportJsonBtn.disabled = false;

    if (state.task === "qa") {
      state.chatHistory.push({ role: "user", content: query });
      state.chatHistory.push({ role: "assistant", content: data.answer });

      const assistantCard = document.createElement("div");
      assistantCard.className = "message-card assistant";
      assistantCard.innerHTML = `
        <div class="message-role">Research Assistant</div>
        ${renderSimpleMarkdown(data.answer)}
        ${renderMetaStrip(data)}
      `;
      els.chatThread.appendChild(assistantCard);
      assistantCard.scrollIntoView({ behavior: "smooth", block: "end" });
    } else {
      els.reportView.innerHTML = `
        <div class="report-card">
          ${renderStructuredOutput(data.structured_output, data.answer)}
          ${renderMetaStrip(data)}
        </div>
      `;
    }
  } catch (err) {
    const errHtml = `<div class="status-line error">${escapeHtml(err.message)}</div>`;
    if (state.task === "qa") {
      const errCard = document.createElement("div");
      errCard.className = "message-card assistant";
      errCard.innerHTML = errHtml;
      els.chatThread.appendChild(errCard);
    } else {
      els.reportView.innerHTML = `<div class="report-card">${errHtml}</div>`;
    }
  } finally {
    els.runBtn.disabled = false;
    els.runBtn.textContent = MODE_INFO[state.task].button;
  }
}

async function exportReport(format) {
  if (!state.lastResult) return;
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      format,
      title: `research-paper-${state.lastResult.task}`,
      task: state.lastResult.task,
      answer: state.lastResult.answer,
      structured_output: state.lastResult.structured_output,
      citations: state.lastResult.citations,
      verification: state.lastResult.verification,
    }),
  });
  if (!res.ok) return;
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `research-paper-${state.lastResult.task}.${format === "json" ? "json" : "md"}`;
  a.click();
  URL.revokeObjectURL(url);
}

// Event wiring
els.pdfInput.addEventListener("change", (e) => uploadFiles(e.target.files));
els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

els.selectAllBtn.addEventListener("click", () => {
  state.papers.forEach((p) => state.selectedPaperIds.add(p.paper_id));
  renderPaperList();
});
els.selectNoneBtn.addEventListener("click", () => {
  state.selectedPaperIds.clear();
  renderPaperList();
});

els.topKRange.addEventListener("input", () => {
  els.topKValue.textContent = els.topKRange.value;
});

els.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    state.task = tab.dataset.task;
    updateModeUI();
  });
});

els.quickChips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  state.task = "qa";
  updateModeUI();
  els.promptInput.value = chip.dataset.prompt || "";
  els.promptInput.focus();
});

els.promptForm.addEventListener("submit", runWorkflow);
els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    runWorkflow();
  }
});

els.exportMdBtn.addEventListener("click", () => exportReport("markdown"));
els.exportJsonBtn.addEventListener("click", () => exportReport("json"));

// Initialize
updateModeUI();
fetchHealth();
fetchPapers();
