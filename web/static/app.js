const form = document.querySelector("#ask-form");
const statusEl = document.querySelector("#status");
const submit = document.querySelector("#submit");
const reload = document.querySelector("#reload");

const fields = {
  question: document.querySelector("#question"),
  embedding_allow_download: document.querySelector("#embedding_allow_download"),
  rerank: document.querySelector("#rerank"),
  rerank_method: document.querySelector("#rerank_method"),
  hyde_mode: document.querySelector("#hyde_mode"),
  enable_nli: document.querySelector("#enable_nli"),
  enable_self_correction: document.querySelector("#enable_self_correction"),
  chunk_strategy: document.querySelector("#chunk_strategy"),
  chat_mode: document.querySelector("#chat_mode"),
  retrieval_method: document.querySelector("#retrieval_method"),
  vector_db: document.querySelector("#vector_db"),
  response_mode: document.querySelector("#response_mode"),
  provider: document.querySelector("#provider"),
  ollama_model: document.querySelector("#ollama_model"),
  top_k: document.querySelector("#top_k"),
  threshold: document.querySelector("#threshold"),
};

const output = {
  answer: document.querySelector("#answer"),
  mode: document.querySelector("#mode-pill"),
  answerSource: document.querySelector("#answer_source"),
  confidence: document.querySelector("#confidence"),
  retrievalSimilarity: document.querySelector("#retrieval_similarity"),
  answerSimilarity: document.querySelector("#answer_similarity"),
  queryContextSim: document.querySelector("#query_context_sim"),
  retrievalVerdict: document.querySelector("#retrieval_verdict"),
  hallucination: document.querySelector("#hallucination_flag"),
  evidence: document.querySelector("#evidence"),
  diagnostics: document.querySelector("#diagnostics"),
};

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setBusy(true);

  const payload = {
    question: fields.question.value.trim(),
    embedding_allow_download: fields.embedding_allow_download.checked,
    rerank: fields.rerank.checked,
    rerank_method: fields.rerank_method.value,
    hyde: fields.hyde_mode.value !== "off",
    hyde_mode: fields.hyde_mode.value !== "off" ? fields.hyde_mode.value : "auto",
    enable_nli: fields.enable_nli.checked,
    enable_self_correction: fields.enable_self_correction.checked,
    chunk_strategy: fields.chunk_strategy.value,
    chat_mode: fields.chat_mode.value,
    retrieval_method: fields.retrieval_method.value,
    vector_db: fields.vector_db.value,
    response_mode: fields.response_mode.value,
    provider: fields.provider.value,
    ollama_model: fields.ollama_model.value.trim() || "llama3.2",
    top_k: Number(fields.top_k.value),
    threshold: Number(fields.threshold.value),
  };

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error(`Request failed with status ${response.status}`);
    }

    const data = await response.json();
    renderResult(data);
    statusEl.textContent = "Ready";
  } catch (error) {
    statusEl.textContent = "Error";
    output.answer.textContent = error.message;
    output.evidence.innerHTML = "";
    output.diagnostics.innerHTML = "";
  } finally {
    setBusy(false);
  }
});

reload.addEventListener("click", async () => {
  reload.disabled = true;
  statusEl.textContent = "Reloading";
  try {
    const response = await fetch("/api/reload", { method: "POST" });
    if (!response.ok) {
      throw new Error(`Reload failed with status ${response.status}`);
    }
    const data = await response.json();
    statusEl.textContent = `Reloaded ${data.cleared_cached_pipelines}`;
  } catch (error) {
    statusEl.textContent = "Reload error";
    output.answer.textContent = error.message;
  } finally {
    reload.disabled = false;
  }
});

function setBusy(isBusy) {
  submit.disabled = isBusy;
  reload.disabled = isBusy;
  submit.textContent = isBusy ? "Thinking..." : "Ask";
  statusEl.textContent = isBusy ? "Running" : statusEl.textContent;
}

function renderResult(data) {
  output.answer.textContent = data.answer || "No answer returned.";
  output.mode.textContent = data.mode;
  output.answerSource.textContent = data.answer_source === "general_llm" ? "LLM" : "RAG";
  output.confidence.textContent = formatScore(data.confidence);
  output.retrievalSimilarity.textContent = formatScore(data.retrieval_similarity);
  output.answerSimilarity.textContent = formatScore(data.answer_similarity);
  output.hallucination.textContent = data.hallucination_flag ? "Yes" : "No";
  output.hallucination.className = data.hallucination_flag ? "bad" : "";

  // Query-Context Sim — highlight red when below 0.5
  const qcSim = data.query_context_sim;
  output.queryContextSim.textContent = formatScore(qcSim);
  output.queryContextSim.className =
    typeof qcSim === "number" && qcSim < 0.5 ? "bad" : "";

  // Retrieval Verdict — 3-way colour badge
  const verdict = data.retrieval_verdict || "unchecked";
  const verdictLabels = {
    valid: "✅ Valid",
    low_context_relevance: "🔴 Low Context Relevance",
    possible_hallucination: "⚠️ Possible Hallucination",
    unchecked: "-",
  };
  const verdictClasses = {
    valid: "good",
    low_context_relevance: "bad",
    possible_hallucination: "warn",
    unchecked: "",
  };
  output.retrievalVerdict.textContent = verdictLabels[verdict] ?? verdict;
  output.retrievalVerdict.className = verdictClasses[verdict] ?? "";

  output.evidence.innerHTML = "";
  for (const item of data.evidence || []) {
    const card = document.createElement("article");
    card.className = "evidence-card";

    const meta = document.createElement("div");
    meta.className = "evidence-meta";
    meta.textContent = `#${item.rank}  score ${formatScore(item.score)}  source ${item.source}`;

    const text = document.createElement("p");
    text.textContent = item.text;

    card.append(meta, text);
    output.evidence.append(card);
  }

  output.diagnostics.innerHTML = "";
  for (const [key, value] of Object.entries(data.diagnostics || {})) {
    if (value === null || value === undefined || value === "") {
      continue;
    }
    const row = document.createElement("div");
    const name = document.createElement("span");
    const content = document.createElement("strong");
    name.textContent = key.replaceAll("_", " ");
    content.textContent = String(value);
    row.append(name, content);
    output.diagnostics.append(row);
  }
}

function formatScore(value) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }
  return value.toFixed(3);
}
