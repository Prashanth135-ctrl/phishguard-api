// ============================================================
// PhishGuard AI - popup.js
// Premium interactive popup with animated threat visualization.
//
// States: scanning (idle), safe (green), blocked (red danger)
// Features: animated threat ring, flag pills, model status,
//           tier badge, proceed-anyway override.
// ============================================================

const params       = new URLSearchParams(location.search);
const isBlocked    = params.get("blocked") === "1";
const blockedUrl   = params.get("url");
const blockedScore = params.get("score") || "0";
const blockedMethod= params.get("method") || "AI";

// ── Utility: human-readable detection method labels ──────────
function getMethodLabel(method) {
  const labels = {
    "whitelist":                  "Trusted domain",
    "heuristic":                  "URL pattern analysis",
    "heuristic-fallback":         "URL patterns (offline)",
    "bert_nlp":                   "BERT NLP model",
    "bert_gnn_heuristic":         "BERT + GNN + Heuristics",
    "bert_gnn":                   "BERT + GNN ensemble",
    "full_ensemble_bert_gnn_cnn": "Full AI ensemble"
  };
  return labels[method] || method;
}

function getTierNumber(method) {
  if (method === "whitelist") return 1;
  if (method.includes("heuristic")) return 2;
  if (method.includes("cnn")) return 4;
  return 3;
}

// ── Render: BLOCKED state ────────────────────────────────────
function renderBlocked(url, score, method) {
  const tier     = getTierNumber(method);
  const pct      = Math.min(Number(score), 100);
  const offset   = 188.5 - (188.5 * pct / 100);
  const decodedUrl = decodeURIComponent(url);
  const shortUrl   = decodedUrl.length > 55 ? decodedUrl.substring(0, 55) + "…" : decodedUrl;

  // Update header
  document.getElementById("shield-icon").className = "shield-icon blocked-icon";
  document.getElementById("shield-icon").textContent = "⚠";
  document.getElementById("status-dot").className = "status-dot danger";

  return `
    <div class="status-card blocked-card">
      <div class="card-top">
        <div class="card-info">
          <div class="status-label">⚠ Threat Detected</div>
          <div class="status-title">Phishing Blocked</div>
          <div class="status-url">${shortUrl}</div>
          <div class="status-detail">
            Detected by: <strong>${getMethodLabel(method)}</strong>
          </div>
        </div>
        <div class="threat-ring blocked-ring">
          <svg viewBox="0 0 72 72">
            <circle class="ring-bg" cx="36" cy="36" r="30"/>
            <circle class="ring-fill" cx="36" cy="36" r="30" style="stroke-dashoffset:${offset}"/>
          </svg>
          <div class="ring-text">
            <div class="ring-percent">${pct}%</div>
            <div class="ring-label">Threat</div>
          </div>
        </div>
      </div>

      <div class="flags-section">
        <div class="flags-title">Threat indicators</div>
        <div class="flags-wrap" id="flags-wrap">
          ${buildFlagPills(decodedUrl, method, pct)}
        </div>
      </div>

      <div class="tier-badge">
        Detection: Tier <span class="tier-num">${tier}</span> — ${getMethodLabel(method)}
      </div>

      <button class="proceed-btn" onclick="proceedAnyway()">
        ⚠ I understand the risk — proceed anyway
      </button>
    </div>
  `;
}

// ── Build contextual flag pills from URL analysis ────────────
function buildFlagPills(url, method, score) {
  const pills = [];
  const u = url.toLowerCase();

  // Suspicious TLD
  const badTLDs = [".xyz",".tk",".ml",".ga",".cf",".gq",".top",".zip",".click",".pw"];
  badTLDs.forEach(tld => {
    if (u.includes(tld)) pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>Suspicious TLD: ${tld}</div>`);
  });

  // Keyword matches
  const keywords = ["login","secure","verify","account","update","confirm","banking","paypal","signin","password","suspend"];
  keywords.forEach(kw => {
    if (u.includes(kw)) pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>Keyword: ${kw}</div>`);
  });

  // IP as hostname
  if (/https?:\/\/\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/.test(url)) {
    pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>IP as hostname</div>`);
  }

  // No HTTPS
  if (url.startsWith("http://")) {
    pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>Missing HTTPS</div>`);
  }

  // High score badge
  if (score >= 70) {
    pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>High confidence: ${score}%</div>`);
  }

  // Method badge
  if (method.includes("cnn")) {
    pills.push(`<div class="flag-pill info"><div class="flag-dot"></div>Visual analysis match</div>`);
  }
  if (method.includes("gnn")) {
    pills.push(`<div class="flag-pill info"><div class="flag-dot"></div>Graph analysis flagged</div>`);
  }

  if (pills.length === 0) {
    pills.push(`<div class="flag-pill danger"><div class="flag-dot"></div>AI ensemble flagged</div>`);
  }

  return pills.join("");
}

// ── Render: SAFE state ───────────────────────────────────────
function renderSafe(url, method, tier) {
  const shortUrl = url.length > 55 ? url.substring(0, 55) + "…" : url;

  // Update header
  document.getElementById("shield-icon").className = "shield-icon safe-icon";
  document.getElementById("shield-icon").textContent = "🛡";
  document.getElementById("status-dot").className = "status-dot live";

  const ringOffset = tier === 1 ? 188.5 : 188.5 - (188.5 * 5 / 100);

  return `
    <div class="status-card safe-card">
      <div class="card-top">
        <div class="card-info">
          <div class="status-label">✓ Verified Safe</div>
          <div class="status-title">No Threats Found</div>
          <div class="status-url">${shortUrl}</div>
          <div class="status-detail">
            Verified by: <strong>${getMethodLabel(method)}</strong>
          </div>
        </div>
        <div class="threat-ring safe-ring">
          <svg viewBox="0 0 72 72">
            <circle class="ring-bg" cx="36" cy="36" r="30"/>
            <circle class="ring-fill" cx="36" cy="36" r="30" style="stroke-dashoffset:${ringOffset}"/>
          </svg>
          <div class="ring-text">
            <div class="ring-percent">0%</div>
            <div class="ring-label">Threat</div>
          </div>
        </div>
      </div>

      <div class="model-bar">
        <div class="model-chip active"><div class="model-name">BERT</div><div class="model-status">✓</div></div>
        <div class="model-chip active"><div class="model-name">GNN</div><div class="model-status">✓</div></div>
        <div class="model-chip ${tier >= 4 ? 'active' : 'inactive'}"><div class="model-name">CNN</div><div class="model-status">${tier >= 4 ? '✓' : '—'}</div></div>
      </div>

      <div class="tier-badge">
        Verified: Tier <span class="tier-num">${tier}</span> — ${getMethodLabel(method)}
      </div>
    </div>
  `;
}

// ── Render: SCANNING state ───────────────────────────────────
function renderScanning() {
  // Update header
  document.getElementById("shield-icon").className = "shield-icon scanning-icon";
  document.getElementById("shield-icon").textContent = "🛡";
  document.getElementById("status-dot").className = "status-dot idle";

  return `
    <div class="status-card scanning-card">
      <div class="card-top">
        <div class="card-info">
          <div class="status-label">Monitoring</div>
          <div class="status-title">Scanning Active</div>
          <div class="status-detail">Navigate to any website to analyze it in real-time using our AI ensemble.</div>
        </div>
        <div class="threat-ring scanning-ring">
          <svg viewBox="0 0 72 72">
            <circle class="ring-bg" cx="36" cy="36" r="30"/>
            <circle class="ring-fill" cx="36" cy="36" r="30"/>
          </svg>
          <div class="ring-text">
            <div class="ring-percent">—</div>
            <div class="ring-label">Threat</div>
          </div>
        </div>
      </div>
      <div class="model-bar">
        <div class="model-chip active"><div class="model-name">BERT</div><div class="model-status">✓</div></div>
        <div class="model-chip active"><div class="model-name">GNN</div><div class="model-status">✓</div></div>
        <div class="model-chip active"><div class="model-name">CNN</div><div class="model-status">✓</div></div>
      </div>
    </div>
  `;
}

// ── Proceed Anyway handler ───────────────────────────────────
function proceedAnyway() {
  const url = decodeURIComponent(blockedUrl);
  if (url && url.startsWith("http")) {
    chrome.tabs.create({ url });
  }
}

// ── Main render logic ────────────────────────────────────────
if (isBlocked) {
  document.getElementById("status-area").innerHTML =
    renderBlocked(blockedUrl, blockedScore, blockedMethod);
} else {
  chrome.storage.local.get("lastResult", ({ lastResult }) => {
    const area = document.getElementById("status-area");
    if (!lastResult) {
      area.innerHTML = renderScanning();
    } else if (lastResult.status === "blocked") {
      area.innerHTML = renderBlocked(
        encodeURIComponent(lastResult.url),
        lastResult.score || 0,
        lastResult.method || "AI"
      );
    } else {
      area.innerHTML = renderSafe(
        lastResult.url || "",
        lastResult.method || "whitelist",
        lastResult.tier || 1
      );
    }
  });
}
