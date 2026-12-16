// Load history from localStorage or start fresh
let historyData = JSON.parse(localStorage.getItem("fakeNewsHistory") || "[]");

const inputText = document.getElementById("inputText");
const languageSelect = document.getElementById("languageSelect");
const sampleButton = document.getElementById("sampleButton");
const evidenceToggle = document.getElementById("evidenceToggle");
const verifyButton = document.getElementById("verifyButton");
const confidenceRing = document.getElementById("confidenceRing");
const confidenceValue = document.getElementById("confidenceValue");
const predictionValue = document.getElementById("predictionValue");
const summaryValue = document.getElementById("summaryValue");
const notice = document.getElementById("notice");
const predictionBanner = document.getElementById("predictionBanner");
const historyList = document.getElementById("historyList");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const metricsPill = document.getElementById("metricsPill");

const breakdownPanel = document.getElementById("breakdownPanel");
const semanticScoreText = document.getElementById("semanticScoreText");
const tfidfScoreText = document.getElementById("tfidfScoreText");
const semanticBar = document.getElementById("semanticBar");
const tfidfBar = document.getElementById("tfidfBar");
const signalChips = document.getElementById("signalChips");

const evidencePanel = document.getElementById("evidencePanel");
const evidenceStatus = document.getElementById("evidenceStatus");
const evidenceList = document.getElementById("evidenceList");

const SAMPLE_HEADLINES = {
  auto: [
    "Reserve Bank of India issues updated digital payment security guidelines for banks",
    "BREAKING: Secret government scheme will deposit one lakh rupees into every bank account tonight, forward immediately!",
  ],
  en: [
    "NASA confirms Mars rover collected new rock samples from ancient lakebed",
    "URGENT: Drinking warm lemon water with baking soda cures every viral infection in 24 hours!",
  ],
  hi: [
    "भारतीय अंतरिक्ष अनुसंधान संगठन ने संचार उपग्रह का सफल प्रक्षेपण किया",
    "ब्रेकिंग न्यूज़: कल से देश के सभी बैंक अनिश्चितकाल के लिए बंद रहेंगे, तुरंत शेयर करें!",
  ],
  te: [
    "రాష్ట్ర ఆరోగ్య శాఖ గ్రామీణ ప్రాంతాల్లో కొత్త ప్రాథమిక ఆరోగ్య కేంద్రాలను ప్రారంభించింది",
    "తక్షణ హెచ్చరిక: రేపటి నుండి దేశవ్యాప్తంగా మొబైల్ నెట్‌వర్క్ పూర్తిగా నిలిచిపోతుంది!",
  ],
  mr: [
    "राज्य परिवहन विभागाने प्रवाशांसाठी नवीन डिजिटल तिकीट सेवा सुरू केली",
    "धक्कादायक बातमी: उद्यापासून सर्व शाळा कायमस्वरूपी बंद होणार असल्याचा संदेश व्हायरल",
  ],
  gu: [
    "હવામાન વિભાગે આગામી ત્રણ દિવસ દરિયાકાંઠાના વિસ્તારોમાં મધ્યમ વરસાદની આગાહી કરી",
    "તાત્કાલિક શેર કરો: મધરાતથી પેટ્રોલ સંપૂર્ણપણે મફત મળશે તેવો દાવો વાયરલ",
  ],
};
let sampleCursor = 0;

function apiBaseUrl() {
  return window.location.origin && window.location.origin.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8001";
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function safeHttpUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : "#";
  } catch {
    return "#";
  }
}

async function loadModelMetrics() {
  if (!metricsPill) return;
  try {
    const res = await fetch(`${apiBaseUrl()}/metrics`);
    if (!res.ok) throw new Error("Metrics unavailable");
    const metrics = await res.json();
    const acc = Math.round(Number(metrics.models?.ensemble?.accuracy || 0) * 100);
    const f1 = Number(metrics.models?.ensemble?.f1 || 0).toFixed(2);
    const total = metrics.dataset?.total_samples || 0;
    metricsPill.textContent = `Holdout Acc ${acc}% · F1 ${f1} · ${total} samples`;
  } catch {
    metricsPill.textContent = "Hybrid Semantic + TF-IDF";
  }
}

function renderHistory() {
  if (!historyList) return;
  if (historyData.length === 0) {
    historyList.innerHTML =
      '<li class="history-empty">No checks yet. Enter a headline to verify.</li>';
    return;
  }

  historyList.innerHTML = historyData
    .map(
      (item, index) => `
      <li class="history-item" data-index="${index}" title="Click to reload this text">
        <span class="history-text">${escapeHtml(item.text)}</span>
        <span class="history-badge ${item.isFake ? "fake" : "real"}">
          ${escapeHtml(item.label)} (${item.confidence}%)
        </span>
      </li>
    `,
    )
    .join("");

  document.querySelectorAll(".history-item").forEach((el) => {
    el.addEventListener("click", () => {
      const idx = Number(el.getAttribute("data-index"));
      if (historyData[idx]) {
        inputText.value = historyData[idx].text;
        inputText.focus();
        notice.textContent = "Loaded selected headline from history.";
      }
    });
  });
}

function renderModelBreakdown(data) {
  if (!breakdownPanel) return;

  const semFake = Number(data.semantic_fake_prob ?? (data.prediction === "FAKE" ? data.semantic_confidence : 1 - (data.semantic_confidence ?? 0.5)));
  const tfidfFake = Number(data.tfidf_fake_prob ?? (data.prediction === "FAKE" ? data.tfidf_confidence : 1 - (data.tfidf_confidence ?? 0.5)));

  const setBar = (textEl, barEl, fakeProb) => {
    const isFakeSignal = fakeProb >= 0.5;
    const pct = Math.round((isFakeSignal ? fakeProb : 1 - fakeProb) * 100);
    textEl.textContent = `${pct}% ${isFakeSignal ? "FAKE" : "REAL"}`;
    barEl.style.width = `${pct}%`;
    barEl.className = `score-fill ${isFakeSignal ? "fake" : "real"}`;
  };

  setBar(semanticScoreText, semanticBar, semFake);
  setBar(tfidfScoreText, tfidfBar, tfidfFake);

  const signals = Array.isArray(data.top_signals) ? data.top_signals : [];
  if (signals.length === 0) {
    signalChips.innerHTML = '<span class="signal-empty">No strong lexical n-grams matched vocabulary.</span>';
  } else {
    signalChips.innerHTML = signals
      .map(
        (sig) => `
        <span class="signal-chip ${sig.direction === "FAKE" ? "fake" : "real"}" title="Weight ${sig.weight}">
          ${escapeHtml(sig.term)} <em>${sig.direction === "FAKE" ? "↑FAKE" : "↑REAL"}</em>
        </span>`,
      )
      .join("");
  }
  breakdownPanel.hidden = false;
}

function renderEvidence(data) {
  if (!evidencePanel) return;
  const items = Array.isArray(data.evidence) ? data.evidence : [];
  const status = data.evidence_status || "unavailable";

  const statusLabels = {
    ok: `${items.length} reference${items.length === 1 ? "" : "s"} found`,
    no_matches: "No matching articles found",
    unavailable: "Live lookup unavailable",
    disabled: "Live lookup disabled",
    skipped: "Query too short for lookup",
  };
  evidenceStatus.textContent = statusLabels[status] || status;

  if (items.length === 0) {
    evidenceList.innerHTML =
      '<li class="evidence-empty">No external articles retrieved for this text. Cross-check with established news outlets.</li>';
  } else {
    evidenceList.innerHTML = items
      .map((item) => {
        const href = safeHttpUrl(item.url);
        const kindLabel = item.kind === "encyclopedia" ? "Context" : "News";
        const meta = item.published_at
          ? `${escapeHtml(item.source)} · ${escapeHtml(item.published_at)}`
          : escapeHtml(item.source);
        const snippet = item.snippet
          ? `<p class="evidence-snippet">${escapeHtml(item.snippet)}</p>`
          : "";
        return `
          <li class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-kind ${item.kind === "encyclopedia" ? "context" : "news"}">${kindLabel}</span>
              <span class="evidence-meta">${meta}</span>
            </div>
            <a class="evidence-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">
              ${escapeHtml(item.title)}
            </a>
            ${snippet}
          </li>`;
      })
      .join("");
  }
  evidencePanel.hidden = false;
}

async function verifyNews() {
  const text = inputText.value.trim();
  if (!text) {
    notice.textContent = "Please enter a headline or paragraph first.";
    inputText.focus();
    return;
  }

  verifyButton.disabled = true;
  verifyButton.textContent = "Checking…";
  notice.textContent = "Analyzing linguistic signals & checking external sources…";

  try {
    const response = await fetch(`${apiBaseUrl()}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        language_hint: languageSelect ? languageSelect.value : "auto",
        include_evidence: evidenceToggle ? evidenceToggle.checked : true,
      }),
    });
    const data = await response.json();
    if (!response.ok || data.error) {
      throw new Error(data.error || data.detail || "Prediction request failed.");
    }

    const confidence = Math.round(Number(data.confidence) * 100);
    const isFake = data.prediction === "FAKE";
    const label = isFake ? "FAKE" : "REAL";
    const summary = isFake
      ? "Combined semantic and lexical patterns align with misleading or sensational claims. Verify against the references below."
      : "Linguistic and semantic signals align with factual reporting patterns. Confirm source and date below.";

    confidenceValue.textContent = `${confidence}%`;
    predictionValue.textContent = `${data.prediction} · ${data.language_detected || "unknown"}`;
    predictionBanner.textContent = isFake ? "FAKE NEWS" : "REAL NEWS";
    predictionBanner.className = `prediction-banner ${isFake ? "fake" : "real"}`;
    summaryValue.textContent = summary;
    confidenceRing.style.borderColor = isFake ? "#9a6b24" : "#6b8a42";
    notice.textContent = "Analysis complete.";

    renderModelBreakdown(data);
    renderEvidence(data);

    historyData.unshift({ text, label, confidence, isFake });
    if (historyData.length > 15) historyData.pop();
    localStorage.setItem("fakeNewsHistory", JSON.stringify(historyData));
    renderHistory();
  } catch (error) {
    notice.textContent = `Model unavailable: ${error.message}`;
  } finally {
    verifyButton.disabled = false;
    verifyButton.textContent = "Verify News";
  }
}

verifyButton.addEventListener("click", verifyNews);
inputText.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    verifyNews();
  }
});

if (sampleButton) {
  sampleButton.addEventListener("click", () => {
    const key = languageSelect ? languageSelect.value : "auto";
    const pool = SAMPLE_HEADLINES[key] || SAMPLE_HEADLINES.en;
    inputText.value = pool[sampleCursor % pool.length];
    sampleCursor += 1;
    inputText.focus();
    notice.textContent = "Loaded sample text. Click Verify News to analyze.";
  });
}

document
  .getElementById("themeToggle")
  .addEventListener("click", () => document.body.classList.toggle("dark"));

if (clearHistoryBtn) {
  clearHistoryBtn.addEventListener("click", () => {
    historyData = [];
    localStorage.removeItem("fakeNewsHistory");
    renderHistory();
    notice.textContent = "History cleared.";
  });
}

renderHistory();
loadModelMetrics();
