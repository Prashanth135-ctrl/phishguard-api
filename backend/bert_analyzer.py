# ============================================================
# PhishGuard AI - bert_analyzer.py
# NLP-based phishing text analysis.
#
# Cloud mode: Uses keyword/pattern matching (no torch needed)
# Local mode: Uses BERT model via PyTorch if available
#
# Architecture: Tier 3a (weight = 0.25 in ensemble)
# ============================================================

import re
import math

print("[PhishGuard] Initializing NLP analyzer...")

# ── Check if PyTorch + transformers are available (local dev) ──
_classifier = None
_use_bert = False

try:
    from transformers import pipeline
    _classifier = pipeline(
        "text-classification",
        model="mrm8488/bert-tiny-finetuned-sms-spam-detection",
        truncation=True,
        max_length=512,
        device=-1
    )
    _use_bert = True
    print("[PhishGuard] BERT model loaded (PyTorch mode)")
except Exception:
    print("[PhishGuard] BERT not available — using advanced keyword NLP (cloud mode)")

# ── Phishing term databases ──────────────────────────────────
PHISHING_TERMS = [
    "verify your account", "suspended", "click here immediately",
    "unusual activity", "confirm your identity", "limited time",
    "your password has been", "unauthorized access", "act now",
    "secure your account", "login credentials", "reset password immediately",
    "your account will be", "verify your identity", "we noticed suspicious"
]

PHISHING_KEYWORDS = [
    "login", "secure", "verify", "account", "update", "confirm",
    "banking", "paypal", "signin", "password", "suspend", "alert",
    "restore", "unusual", "limited", "expire", "urgent", "immediately",
    "ebay", "amazon", "apple", "microsoft", "netflix", "wells", "chase"
]

SUSPICIOUS_TLDS = [
    ".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".top",
    ".zip", ".click", ".pw", ".cc", ".biz", ".info", ".work",
    ".surf", ".rest", ".fit", ".cam", ".monster", ".buzz"
]

BRAND_NAMES = [
    "paypal", "google", "apple", "microsoft", "amazon", "netflix",
    "facebook", "instagram", "twitter", "linkedin", "chase", "wells",
    "bankofamerica", "citibank", "usps", "fedex", "dhl", "ebay",
    "dropbox", "adobe", "zoom", "slack", "spotify", "steam"
]


def shannon_entropy(s: str) -> float:
    """Measure randomness of a string. High entropy = suspicious."""
    if not s:
        return 0.0
    prob = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in prob if p > 0)


def clean_url_for_nlp(url: str) -> str:
    """Convert a URL into readable words for analysis."""
    text = url.replace("https://", "").replace("http://", "")
    text = re.sub(r'[-_./=&?%]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _keyword_analysis(url: str, page_title: str, page_snippet: str) -> dict:
    """
    Advanced keyword + pattern-based phishing scoring.
    Works without any ML library — pure Python.
    Uses multiple signal types to approximate BERT-level accuracy.
    """
    combined = f"{url} {page_title} {page_snippet}".lower()
    url_lower = url.lower()
    score = 0.0

    # 1. Phishing keyword hits in URL
    url_kw_hits = sum(1 for kw in PHISHING_KEYWORDS if kw in url_lower)
    score += min(url_kw_hits * 0.08, 0.40)

    # 2. Phishing phrase matches in content
    phrase_hits = sum(1 for p in PHISHING_TERMS if p in combined)
    score += min(phrase_hits * 0.12, 0.48)

    # 3. Suspicious TLD check
    for tld in SUSPICIOUS_TLDS:
        if tld in url_lower:
            score += 0.15
            break

    # 4. Brand name in URL but not the real domain
    for brand in BRAND_NAMES:
        if brand in url_lower:
            # Check if it's NOT the real brand domain
            real_domains = [f"{brand}.com", f"{brand}.org", f"{brand}.net", f"www.{brand}.com"]
            is_real = any(rd in url_lower for rd in real_domains)
            if not is_real:
                score += 0.20  # Brand impersonation
                break

    # 5. Homoglyph detection (l→1, o→0, etc.)
    homoglyphs = [
        ('l', '1'), ('o', '0'), ('a', '@'), ('e', '3'),
        ('s', '5'), ('i', '!'), ('g', '9'), ('t', '7')
    ]
    url_text = clean_url_for_nlp(url)
    for real, fake in homoglyphs:
        for brand in BRAND_NAMES:
            if brand.replace(real, fake) in url_text and brand not in url_text:
                score += 0.25
                break

    # 6. Shannon entropy of domain (random = suspicious)
    try:
        from urllib.parse import urlparse
        host = urlparse(url if url.startswith('http') else 'http://' + url).hostname or ""
        entropy = shannon_entropy(host)
        if entropy > 3.5:
            score += 0.08
        if entropy > 4.0:
            score += 0.07
    except Exception:
        pass

    # 7. IP address as hostname
    if re.match(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url):
        score += 0.20

    # 8. No HTTPS
    if url.startswith("http://"):
        score += 0.05

    # 9. Excessive URL length
    if len(url) > 150:
        score += 0.10
    elif len(url) > 100:
        score += 0.05

    return {
        "bert_phishing_prob": round(min(score, 1.0), 4),
        "phrase_hits":        phrase_hits,
        "label":              "KEYWORD_NLP",
        "confidence":         round(min(score, 1.0), 4)
    }


def analyze_text(url: str, page_title: str = "", page_snippet: str = "") -> dict:
    """
    Analyze URL + page text for phishing indicators.
    Uses BERT if available (local), keyword NLP if not (cloud).
    """
    # If BERT is available, use it
    if _use_bert and _classifier is not None:
        url_text = clean_url_for_nlp(url)
        combined = f"URL: {url_text}. Title: {page_title}. Content: {page_snippet[:300]}"

        text_lower = combined.lower()
        phrase_hits = sum(1 for p in PHISHING_TERMS if p in text_lower)

        result = _classifier(combined[:512])[0]
        label = result["label"].upper()
        confidence = result["score"]

        if "SPAM" in label or "PHISH" in label or label == "LABEL_1":
            raw_phishing_prob = confidence
        else:
            raw_phishing_prob = 1 - confidence

        adjusted = min(raw_phishing_prob + (phrase_hits * 0.07), 1.0)

        return {
            "bert_phishing_prob": round(adjusted, 4),
            "phrase_hits":        phrase_hits,
            "label":              label,
            "confidence":         round(confidence, 4)
        }

    # Fallback: advanced keyword analysis
    return _keyword_analysis(url, page_title, page_snippet)
