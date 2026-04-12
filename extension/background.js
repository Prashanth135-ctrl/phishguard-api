// ============================================================
// PhishGuard AI - background.js
// Service worker: URL interception, cache, API calls, blocking
//
// From architecture doc 6.2:
//   Tier 1: WHITELIST lookup (local Set) → hit → SAFE, stop
//   Tier 2: heuristicScore(url) → ≥ 80 → BLOCK immediately
//   Tier 3+4: fetch(BACKEND_URL, {url, score, title, snippet})
//             → response.is_phishing → BLOCK or SAFE
// ============================================================

// IMPORTANT: Change this to your Render.com URL after deployment
// While testing locally, keep it as http://127.0.0.1:8000/analyze
const BACKEND_URL = "http://127.0.0.1:8000/analyze";
// const BACKEND_URL = "https://YOUR-APP-NAME.onrender.com/analyze"; // use after deploy

// ── In-memory cache (avoids hitting the API for same URL twice) ──────────────
const urlCache = new Map();
const CACHE_TTL_MS = 30 * 60 * 1000; // 30 minutes

function getCached(url) {
  const entry = urlCache.get(url);
  if (!entry) return null;
  if (Date.now() - entry.ts > CACHE_TTL_MS) {
    urlCache.delete(url);
    return null;
  }
  return entry.result;
}

function setCache(url, result) {
  urlCache.set(url, { result, ts: Date.now() });
  // LRU eviction: remove oldest entry if cache exceeds 500
  if (urlCache.size > 500) {
    const firstKey = urlCache.keys().next().value;
    urlCache.delete(firstKey);
  }
}

// ── TIER 1: Local whitelist (instant, no internet needed) ────────────────────
// O(1) Set lookup (~0ms)
const WHITELIST = new Set([
  "google.com","youtube.com","facebook.com","amazon.com","wikipedia.org",
  "twitter.com","instagram.com","linkedin.com","microsoft.com","apple.com",
  "github.com","stackoverflow.com","reddit.com","netflix.com","paypal.com",
  "bankofamerica.com","chase.com","wellsfargo.com","yahoo.com","bing.com",
  "outlook.com","office.com","live.com","microsoft.com","adobe.com",
  "dropbox.com","zoom.us","slack.com","spotify.com","twitch.tv",
  "ebay.com","walmart.com","target.com","bestbuy.com","airbnb.com"
]);

// Extract root domain from a full URL
function getRootDomain(url) {
  try {
    const host = new URL(url).hostname.replace(/^www\./, "");
    const parts = host.split(".");
    return parts.slice(-2).join(".");
  } catch {
    return null;
  }
}

// ── TIER 2: Heuristic scoring (fast local math, no internet) ─────────────────
// Pure regex + math (~1ms)
function heuristicScore(url) {
  let score = 0;
  const u = url.toLowerCase();

  // Suspicious keywords in URL
  const badWords = [
    "login","secure","update","verify","account","banking",
    "confirm","paypal","signin","password","ebayisapi","webscr",
    "suspend","unusual-activity","verify-identity","restore","limited"
  ];
  badWords.forEach(w => { if (u.includes(w)) score += 15; });

  // Too many subdomains (e.g. login.secure.bank.attacker.com)
  try {
    const host = new URL(url).hostname;
    const subCount = host.split(".").length - 2;
    if (subCount > 3) score += 30;
    else if (subCount > 2) score += 15;
  } catch {}

  // IP address as host (very suspicious)
  if (/https?:\/\/\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/.test(url)) score += 50;

  // Excessive URL length
  if (url.length > 150) score += 20;
  else if (url.length > 100) score += 10;

  // Suspicious TLDs
  const badTLDs = [".xyz",".tk",".ml",".ga",".cf",".gq",".top",".zip",".click",".pw"];
  badTLDs.forEach(t => { if (u.includes(t)) score += 20; });

  // HTTP (no HTTPS)
  if (u.startsWith("http://")) score += 10;

  // Excessive hyphens in domain
  if ((u.match(/-/g) || []).length > 3) score += 15;

  return Math.min(score, 100);
}

// ── Store for page signals from content.js ───────────────────────────────────
const pageSignals = new Map(); // tabId → {title, snippet, signals}

// ── Main URL listener ─────────────────────────────────────────────────────────
chrome.webNavigation.onCompleted.addListener(async (details) => {
  if (details.frameId !== 0) return; // Only check the main page, not iframes
  const url = details.url;
  if (!url.startsWith("http")) return; // Skip chrome:// etc.

  const domain = getRootDomain(url);
  if (!domain) return;

  // TIER 1: Whitelist hit → safe, stop here
  if (WHITELIST.has(domain)) {
    chrome.storage.local.set({ lastResult: { url, status: "safe", tier: 1, method: "whitelist" } });
    return;
  }

  // Check cache first
  const cached = getCached(url);
  if (cached) {
    chrome.storage.local.set({ lastResult: cached });
    if (cached.status === "blocked") {
      blockPage(details.tabId, url, cached.score || 0, cached.method);
    }
    return;
  }

  // TIER 2: Heuristic score
  const score = heuristicScore(url);

  if (score >= 80) {
    // Very high local confidence → block immediately without calling backend
    const result = { url, status: "blocked", score, method: "heuristic", tier: 2 };
    setCache(url, result);
    chrome.storage.local.set({ lastResult: result });
    blockPage(details.tabId, url, score, "heuristic");
    return;
  }

  // TIER 3 + 4: Send to backend AI for deep analysis
  // Include page_title and page_snippet from content.js if available
  const signals = pageSignals.get(details.tabId) || {};
  const pageTitle = signals.title || "";
  const pageSnippet = signals.snippet || "";

  try {
    const response = await fetch(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        heuristic_score: score,
        page_title: pageTitle,
        page_snippet: pageSnippet
      })
    });

    if (!response.ok) throw new Error(`Server error: ${response.status}`);
    const result = await response.json();

    // Use the backend's verdict directly — it applies the full ensemble logic
    const finalResult = {
      url,
      status: result.is_phishing ? "blocked" : "safe",
      score: Math.round(result.confidence * 100),
      confidence: result.confidence,
      method: result.method,
      tier: result.tier || 3
    };

    setCache(url, finalResult);
    chrome.storage.local.set({ lastResult: finalResult });

    if (finalResult.status === "blocked") {
      blockPage(details.tabId, url, finalResult.score, finalResult.method);
    }

  } catch (err) {
    // Backend unreachable → fall back to heuristic only
    console.log("PhishGuard: backend unreachable, using heuristic fallback", err.message);
    if (score >= 50) {
      const result = { url, status: "blocked", score, method: "heuristic-fallback", tier: 2 };
      setCache(url, result);
      chrome.storage.local.set({ lastResult: result });
      blockPage(details.tabId, url, score, "heuristic-fallback");
    } else {
      chrome.storage.local.set({
        lastResult: { url, status: "safe", score, method: "heuristic-fallback", tier: 2 }
      });
    }
  }

  // Clean up stored signals for this tab
  pageSignals.delete(details.tabId);

}, { url: [{ schemes: ["http", "https"] }] });

// ── Block a page by redirecting to the warning popup ─────────────────────────
// From architecture doc 6.3:
//   1. Store result in chrome.storage.local
//   2. Redirect tab to popup.html?blocked=1&url=...&score=...&method=...
//   3. Popup renders warning page with risk score and "Proceed Anyway" button
function blockPage(tabId, url, score, method) {
  const blocked = { url, status: "blocked", score: Math.round(score), method };
  chrome.storage.local.set({ lastResult: blocked });
  chrome.tabs.update(tabId, {
    url: chrome.runtime.getURL("popup.html") +
         "?blocked=1&url=" + encodeURIComponent(url) +
         "&score=" + Math.round(score) +
         "&method=" + encodeURIComponent(method)
  });
}

// Listen for page signals from content.js
chrome.runtime.onMessage.addListener((msg, sender) => {
  if (msg.type === "page_signals") {
    // Store page metadata for use when analyzing the URL
    if (sender.tab) {
      pageSignals.set(sender.tab.id, {
        title: msg.title || "",
        snippet: msg.snippet || "",
        signals: msg.signals || []
      });
    }

    // Log any detected phishing signals
    if (msg.signals && msg.signals.length > 0) {
      console.log("PhishGuard page signals:", msg.signals, "from:", msg.url);
    }
  }
});

// Clean up when tab is closed
chrome.tabs.onRemoved.addListener((tabId) => {
  pageSignals.delete(tabId);
});
