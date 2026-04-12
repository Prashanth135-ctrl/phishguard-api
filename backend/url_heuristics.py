# ============================================================
# PhishGuard AI - url_heuristics.py
# Tier 2: Server-side URL scoring using rule-based heuristics.
# Fast and requires no AI model. Pure Python regex, no I/O.
#
# Returns a score 0-100 where higher = more suspicious.
# Latency budget: < 2ms
# ============================================================

import re
from urllib.parse import urlparse

SUSPICIOUS_KEYWORDS = [
    "login", "secure", "update", "verify", "account", "banking",
    "confirm", "paypal", "signin", "password", "webscr", "suspend",
    "unusual-activity", "verify-identity", "limited", "restore",
    "alert", "security", "locked", "unlock", "reactivate"
]

BAD_TLDS = {
    ".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".top",
    ".zip", ".click", ".pw", ".cc", ".biz"
}

def analyze_url(url: str) -> dict:
    """
    Score a URL from 0-100 for phishing probability using rule-based heuristics.

    Checks performed:
    - IP address as host
    - Excessive subdomains
    - Suspicious TLDs
    - Phishing keywords in URL
    - Excessive hyphens in domain
    - URL length anomalies
    - Missing HTTPS
    - Double slashes in path (obfuscation)
    - URL encoding obfuscation
    - @ symbol redirection trick

    Returns: { score, flags, is_suspicious }
    """
    score = 0
    flags = []

    try:
        parsed = urlparse(url)
        host   = parsed.hostname or ""
        path   = parsed.path.lower()
        full   = url.lower()

        # IP address as host (very suspicious - legit sites use domain names)
        if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host):
            score += 50
            flags.append("ip_as_host")

        # Count subdomains
        parts = host.split(".")
        subdomain_count = len(parts) - 2
        if subdomain_count > 3:
            score += 30
            flags.append("excessive_subdomains")
        elif subdomain_count > 2:
            score += 15
            flags.append("many_subdomains")

        # Suspicious TLD
        for tld in BAD_TLDS:
            if host.endswith(tld):
                score += 20
                flags.append(f"bad_tld:{tld}")
                break

        # Suspicious keywords in URL
        for kw in SUSPICIOUS_KEYWORDS:
            if kw in full:
                score += 12
                flags.append(f"keyword:{kw}")
                if score > 60:
                    break  # Stop early if already high score

        # Excessive hyphens in domain (attacker.secure-login-bank.xyz)
        if host.count("-") > 3:
            score += 15
            flags.append("excessive_hyphens")

        # URL length
        if len(url) > 150:
            score += 20
            flags.append("very_long_url")
        elif len(url) > 100:
            score += 10
            flags.append("long_url")

        # No HTTPS
        if parsed.scheme == "http":
            score += 10
            flags.append("no_https")

        # Double slashes in path (obfuscation trick)
        if "//" in path:
            score += 15
            flags.append("double_slash_in_path")

        # URL encoding obfuscation (%40 = @, %2F = /, etc.)
        if any(enc in url for enc in ["%40", "%2F", "%3A", "%20"]):
            score += 10
            flags.append("url_encoding_obfuscation")

        # @ symbol in URL (redirects to different domain)
        if "@" in full:
            score += 25
            flags.append("at_symbol_in_url")

    except Exception as e:
        score += 5
        flags.append("parse_error")

    return {
        "score": min(score, 100),
        "flags": flags,
        "is_suspicious": score >= 40
    }
