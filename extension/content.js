// ============================================================
// PhishGuard AI - content.js
// This script runs INSIDE every webpage you visit.
// It scans the page content for phishing indicators.
//
// From architecture doc 6.2:
//   ├── Check password forms posting to external domains
//   ├── Detect brand names in <title> that don't match hostname
//   ├── Scan for urgency language ("account suspended", etc.)
//   └── Find hidden iframes (display:none, 1x1px)
//       └── Send signals → background.js
//
// Also extracts page_title and page_snippet for BERT analysis.
// ============================================================

(function () {
  const signals = [];

  // ── Extract page metadata for BERT (doc 2.2) ─────────────────────────────
  const pageTitle = document.title || "";
  const pageSnippet = (document.body?.innerText || "").substring(0, 500);

  // ── Check 1: Password field posting to external domain ────────────────────
  const passwordFields = document.querySelectorAll('input[type="password"]');
  passwordFields.forEach(field => {
    const form = field.closest("form");
    if (form) {
      const action = form.getAttribute("action") || "";
      if (action.startsWith("http") && !action.includes(location.hostname)) {
        signals.push({ type: "external_form_post", detail: action });
      }
    }
  });

  // ── Check 2: Brand impersonation in page title ─────────────────────────────
  const title = document.title.toLowerCase();
  const brands = [
    "paypal", "amazon", "apple", "microsoft", "google", "netflix",
    "facebook", "instagram", "bank of america", "chase", "wells fargo",
    "citibank", "hdfc", "icici", "sbi", "axis bank", "hsbc", "barclays"
  ];
  brands.forEach(brand => {
    if (
      title.includes(brand) &&
      !location.hostname.toLowerCase().includes(brand.replace(/\s+/g, ""))
    ) {
      signals.push({ type: "brand_impersonation", brand });
    }
  });

  // ── Check 3: Urgency language in page text ─────────────────────────────────
  const bodyText = (document.body?.innerText || "").toLowerCase();
  const urgencyPhrases = [
    "your account has been suspended",
    "verify your identity immediately",
    "unusual login activity detected",
    "your account will be closed",
    "click here to restore access",
    "act now or lose access",
    "limited time to verify",
    "confirm your identity",
    "unauthorized access detected",
    "your password has been compromised"
  ];
  urgencyPhrases.forEach(phrase => {
    if (bodyText.includes(phrase)) {
      signals.push({ type: "urgency_language", phrase });
    }
  });

  // ── Check 4: Hidden iframes (used to steal credentials) ───────────────────
  const iframes = document.querySelectorAll("iframe");
  iframes.forEach(iframe => {
    const style = window.getComputedStyle(iframe);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      style.opacity === "0" ||
      parseInt(style.width) <= 1 ||
      parseInt(style.height) <= 1
    ) {
      signals.push({ type: "hidden_iframe" });
    }
  });

  // ── Send signals + page metadata to background.js ─────────────────────────
  // Always send — even with no signals — so background.js has title/snippet
  chrome.runtime.sendMessage({
    type: "page_signals",
    signals,
    title: pageTitle,
    snippet: pageSnippet,
    url: location.href
  });
})();
