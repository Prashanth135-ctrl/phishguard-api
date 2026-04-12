# ============================================================
# PhishGuard AI - main.py
# The main backend server. This is what Chrome talks to.
#
# WHERE TO RUN: your laptop (for local testing) OR Render.com
# HOW TO RUN:   uvicorn main:app --reload --port 8000
# TEST IT:      http://127.0.0.1:8000/health
# ============================================================

import os
import sys
import asyncio
import time
from collections import OrderedDict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# Add subfolders to Python path so we can import from gnn/ and cnn/
# Support both local (subfolder) and Render (flat) layouts
_base = os.path.dirname(os.path.abspath(__file__))
for sub in ['gnn', 'cnn']:
    _sub_path = os.path.join(_base, sub)
    if os.path.isdir(_sub_path):
        sys.path.insert(0, _sub_path)

# Import our modules
from url_heuristics  import analyze_url
from bert_analyzer   import analyze_text
from visual_analyzer import take_screenshot, analyze_visual_basic
from email_analyzer  import analyze_email

# Try to import GNN — supports both flat and subfolder layouts
GNN_AVAILABLE = False
try:
    from gnn_inference import analyze_url_with_gnn
    GNN_AVAILABLE = True
    print("[PhishGuard] GNN module loaded (flat)")
except ImportError:
    try:
        from gnn.gnn_inference import analyze_url_with_gnn
        GNN_AVAILABLE = True
        print("[PhishGuard] GNN module loaded (subfolder)")
    except Exception as e:
        print(f"[PhishGuard] GNN not available: {e}")

# Try to import CNN — supports both flat and subfolder layouts
CNN_AVAILABLE = False
try:
    from cnn_model import load_cnn, preprocess_screenshot
    from screenshot_hasher import check_brand_impersonation
    CNN_WEIGHTS = os.path.join(_base, "cnn_weights.pt")
    _cnn_model  = load_cnn(CNN_WEIGHTS if os.path.exists(CNN_WEIGHTS) else None)
    CNN_AVAILABLE = True
    print("[PhishGuard] CNN module loaded (flat)")
except ImportError:
    try:
        from cnn.cnn_model import load_cnn, preprocess_screenshot
        from cnn.screenshot_hasher import check_brand_impersonation
        CNN_WEIGHTS = os.path.join(_base, "cnn", "cnn_weights.pt")
        _cnn_model  = load_cnn(CNN_WEIGHTS if os.path.exists(CNN_WEIGHTS) else None)
        CNN_AVAILABLE = True
        print("[PhishGuard] CNN module loaded (subfolder)")
    except Exception as e:
        CNN_AVAILABLE = False
        print(f"[PhishGuard] CNN not available: {e}")


# ── In-memory URL cache (LRU, 30-min TTL) ────────────────────────────────────
CACHE_TTL = 30 * 60  # 30 minutes
CACHE_MAX = 500

class URLCache:
    """LRU cache with TTL for URL analysis results."""
    def __init__(self, maxsize=CACHE_MAX, ttl=CACHE_TTL):
        self._cache: OrderedDict = OrderedDict()
        self._maxsize = maxsize
        self._ttl = ttl

    def get(self, url: str):
        if url in self._cache:
            entry = self._cache[url]
            if time.time() - entry["ts"] < self._ttl:
                self._cache.move_to_end(url)
                return entry["result"]
            else:
                del self._cache[url]
        return None

    def set(self, url: str, result: dict):
        self._cache[url] = {"result": result, "ts": time.time()}
        self._cache.move_to_end(url)
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)

_url_cache = URLCache()


# ── FastAPI app setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title="PhishGuard AI Backend",
    version="2.0",
    description="Adaptive ML phishing detection — BERT + GNN + CNN"
)

# Allow Chrome extension to call this API from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response models ───────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url:             str
    heuristic_score: float = 0.0
    page_title:      str   = ""
    page_snippet:    str   = ""
    related_urls:    list  = []

class EmailRequest(BaseModel):
    raw_email:  str
    check_urls: bool = True


# ── Tier 1: Whitelist ─────────────────────────────────────────────────────────
WHITELIST = {
    "google.com","youtube.com","facebook.com","amazon.com","wikipedia.org",
    "twitter.com","instagram.com","linkedin.com","microsoft.com","apple.com",
    "github.com","stackoverflow.com","reddit.com","netflix.com","paypal.com",
    "bankofamerica.com","chase.com","wellsfargo.com","yahoo.com","bing.com",
    "outlook.com","office.com","live.com","adobe.com","dropbox.com",
    "zoom.us","slack.com","spotify.com","twitch.tv","ebay.com",
    "walmart.com","target.com","bestbuy.com","airbnb.com",
}

def get_root_domain(url: str) -> str:
    """Extract root domain from a URL."""
    from urllib.parse import urlparse
    try:
        host = urlparse(url).hostname or ""
        host = host.replace("www.", "")
        parts = host.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host
    except Exception:
        return ""


# ── Main URL analysis endpoint ────────────────────────────────────────────────
@app.post("/analyze")
async def analyze_endpoint(req: AnalyzeRequest):
    """
    Full URL phishing analysis (Tiers 1-4).

    Ensemble weights from architecture doc:
      Tier 3:  P₃ = 0.45·P_bert + 0.35·P_gnn + 0.20·H_norm
      Tier 4:  P_final = 0.55·P₃ + 0.30·P_cnn + brand_boost

    Decision thresholds:
      P₃ ≥ 0.85  → BLOCK immediately
      P₃ < 0.40  → SAFE immediately
      0.40 ≤ P₃ < 0.85 → invoke Tier 4 (CNN + brand check)
      P_final ≥ 0.65 → BLOCK
      else → SAFE
    """
    url     = req.url
    details = {}

    # ── TIER 1: Whitelist check (O(1) lookup) ──────────────────────────────
    root = get_root_domain(url)
    if root in WHITELIST:
        return {
            "url":         url,
            "is_phishing": False,
            "confidence":  0.0,
            "method":      "whitelist",
            "status":      "safe",
            "tier":        1,
            "details":     {"whitelisted_domain": root}
        }

    # ── Check server-side cache ────────────────────────────────────────────
    cached = _url_cache.get(url)
    if cached is not None:
        return cached

    # ── TIER 2: Server-side heuristic scoring ──────────────────────────────
    heuristic      = analyze_url(url)
    h_norm         = heuristic["score"] / 100.0
    browser_h_norm = req.heuristic_score / 100.0
    combined_h     = max(h_norm, browser_h_norm)
    details["heuristic"] = heuristic

    # ── TIER 3a: BERT NLP analysis ─────────────────────────────────────────
    bert        = analyze_text(url, req.page_title, req.page_snippet)
    bert_prob   = bert["bert_phishing_prob"]
    details["bert"] = bert

    # ── TIER 3b: GNN domain graph analysis ────────────────────────────────
    if GNN_AVAILABLE:
        gnn      = analyze_url_with_gnn(url, req.related_urls)
        gnn_prob = gnn["gnn_phish_prob"]
        details["gnn"] = gnn
    else:
        gnn_prob = bert_prob * 0.8  # rough estimate when GNN not trained yet
        details["gnn"] = {"gnn_phish_prob": gnn_prob, "note": "estimated_from_bert"}

    # ── Tier 3 ensemble score ──────────────────────────────────────────────
    # P₃ = 0.25·P_bert + 0.55·P_gnn + 0.20·H_norm
    tier3_score = (bert_prob * 0.25) + (gnn_prob * 0.55) + (combined_h * 0.20)
    details["tier3_score"] = round(tier3_score, 4)

    # P₃ ≥ 0.85: High confidence from Tier 3 alone → BLOCK immediately
    if tier3_score >= 0.85:
        result = {
            "url":         url,
            "is_phishing": True,
            "confidence":  round(tier3_score, 4),
            "method":      "bert_gnn_heuristic",
            "status":      "blocked",
            "tier":        3,
            "details":     details
        }
        _url_cache.set(url, result)
        return result

    # P₃ < 0.40: High confidence legitimate → SAFE immediately
    if tier3_score < 0.40:
        result = {
            "url":         url,
            "is_phishing": False,
            "confidence":  round(tier3_score, 4),
            "method":      "bert_gnn",
            "status":      "safe",
            "tier":        3,
            "details":     details
        }
        _url_cache.set(url, result)
        return result

    # ── TIER 4: CNN visual analysis (borderline cases 0.40 ≤ P₃ < 0.85) ──
    if CNN_AVAILABLE:
        screenshot = await take_screenshot(url)
        if screenshot:
            # Brand impersonation check (fast perceptual hash)
            brand_check  = check_brand_impersonation(screenshot, url)
            details["brand"] = brand_check
            brand_boost  = 0.25 if brand_check.get("impersonation_detected") else 0.0

            # Deep CNN classifier
            try:
                tensor   = preprocess_screenshot(screenshot)
                cnn_prob = _cnn_model.predict_proba(tensor)
                details["cnn_prob"] = round(cnn_prob, 4)
            except Exception as e:
                cnn_prob = 0.3
                details["cnn_error"] = str(e)

            # Final ensemble: P_final = 0.55·P₃ + 0.30·P_cnn + brand_boost
            final = min((tier3_score * 0.55) + (cnn_prob * 0.30) + brand_boost, 1.0)
            is_phishing = final >= 0.65

            result = {
                "url":         url,
                "is_phishing": is_phishing,
                "confidence":  round(final, 4),
                "method":      "full_ensemble_bert_gnn_cnn",
                "status":      "blocked" if is_phishing else "safe",
                "tier":        4,
                "details":     details
            }
            _url_cache.set(url, result)
            return result

    # Tier 4 not available or screenshot failed → use Tier 3 score
    is_phishing = tier3_score >= 0.65  # conservative threshold when CNN unavailable
    result = {
        "url":         url,
        "is_phishing": is_phishing,
        "confidence":  round(tier3_score, 4),
        "method":      "bert_gnn",
        "status":      "blocked" if is_phishing else "safe",
        "tier":        3,
        "details":     details
    }
    _url_cache.set(url, result)
    return result


# ── Email analysis endpoint ───────────────────────────────────────────────────
@app.post("/analyze/email")
async def analyze_email_endpoint(req: EmailRequest):
    """
    Email phishing analysis.
    Uses BERT + header authentication + brand spoofing + urgency detection.
    Optionally analyzes URLs extracted from the email body.
    """
    result = analyze_email(req.raw_email.encode(), return_urls=req.check_urls)

    # Also analyze extracted URLs from the email body
    if req.check_urls and result.get("extracted_urls"):
        url_verdicts = []
        for u in result["extracted_urls"][:5]:
            try:
                r = await analyze_endpoint(AnalyzeRequest(url=u))
                url_verdicts.append({
                    "url":         u,
                    "is_phishing": r["is_phishing"],
                    "confidence":  r["confidence"]
                })
            except Exception:
                pass
        result["url_verdicts"] = url_verdicts

    return result


# ── Health check endpoint ─────────────────────────────────────────────────────
@app.get("/health")
def health():
    """
    Liveness probe for keep-alive and monitoring.
    Returns module availability and training status.
    """
    return {
        "status":      "ok",
        "version":     "2.0",
        "gnn_trained": os.path.exists(
            os.path.join(os.path.dirname(__file__), "gnn", "gnn_weights.pt")
        ),
        "cnn_trained": os.path.exists(
            os.path.join(os.path.dirname(__file__), "cnn", "cnn_weights.pt")
        ),
        "modules": {
            "bert": True,
            "gnn":  GNN_AVAILABLE,
            "cnn":  CNN_AVAILABLE
        }
    }


# ── Run directly (for local testing) ─────────────────────────────────────────
# To start: uvicorn main:app --reload --port 8000
