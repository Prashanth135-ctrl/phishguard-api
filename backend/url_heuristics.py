# ============================================================
# PhishGuard AI - url_heuristics.py
# Tier 2: Heuristic Rule Engine — 15 independent signals
#
# Pure Python regex ONLY — ZERO I/O, ZERO ML, ZERO network
# All regex patterns precompiled in __init__ for < 2ms latency
# Max raw score: 135 → normalized to 0-100
# Decision: score >= 80 → BLOCK | < 80 → pass to Tier 3
# ============================================================

from __future__ import annotations

import re
import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple
from urllib.parse import urlparse, parse_qs


@dataclass
class HeuristicResult:
    """Result from the Tier 2 heuristic scoring engine."""
    score: int                    # 0-100 normalized score
    signals: List[str] = field(default_factory=list)  # human-readable triggered rules
    raw_score: int = 0            # pre-normalization total (max 135)


MAX_RAW_SCORE: int = 135


class HeuristicScorer:
    """
    Tier 2 Heuristic Rule Engine.

    Scores URLs 0-100 across 15 independent regex/math signals.
    All regex patterns are precompiled in __init__ (called once at startup).
    The score() method runs all 15 checks in < 2ms on standard hardware.
    """

    def __init__(self) -> None:
        # ── Precompile ALL regex patterns (called once) ──────────────
        self._re_ip_hostname = re.compile(
            r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"
        )

        self._suspicious_tlds: frozenset[str] = frozenset({
            ".xyz", ".tk", ".ml", ".ga", ".cf",
            ".gq", ".pw", ".top", ".click",
        })

        self._phishing_keywords: Tuple[str, ...] = (
            "login", "verify", "secure", "update", "account",
            "banking", "signin", "reset", "confirm", "suspend",
            "webscr", "cmd", "payment", "alert",
        )
        self._re_phishing_keywords = re.compile(
            r"(?:" + "|".join(re.escape(kw) for kw in self._phishing_keywords) + r")",
            re.IGNORECASE,
        )

        self._brand_names: Tuple[str, ...] = (
            "paypal", "google", "apple", "microsoft", "amazon",
            "netflix", "facebook", "instagram", "chase",
            "wellsfargo", "bankofamerica",
        )
        self._brand_legitimate_domains: dict[str, frozenset[str]] = {
            brand: frozenset({
                f"{brand}.com", f"www.{brand}.com",
                f"{brand}.org", f"{brand}.net",
            })
            for brand in self._brand_names
        }
        self._re_brands = re.compile(
            r"(?:" + "|".join(re.escape(b) for b in self._brand_names) + r")",
            re.IGNORECASE,
        )

        self._re_non_standard_port = re.compile(
            r":(\d+)", re.IGNORECASE,
        )
        self._standard_ports: frozenset[int] = frozenset({80, 443, 8080})

        self._re_double_slash = re.compile(r"(?<=.)//")

        self._re_url_encoded = re.compile(r"%[0-9A-Fa-f]{2}")

    # ── Public API ───────────────────────────────────────────────────

    def score(self, url: str) -> HeuristicResult:
        """
        Score a raw URL string from 0-100 for phishing probability.
        Runs all 15 checks. Returns HeuristicResult with signals.
        """
        raw_score: int = 0
        signals: List[str] = []

        # Parse URL once, reuse across all checks
        try:
            parsed = urlparse(url if "://" in url else f"http://{url}")
        except Exception:
            return HeuristicResult(score=0, signals=["parse_error"], raw_score=0)

        hostname: str = (parsed.hostname or "").lower()
        path: str = parsed.path or ""
        query: str = parsed.query or ""
        url_lower: str = url.lower()

        # Extract domain (without subdomains) for brand check
        host_parts = hostname.split(".")
        domain = ".".join(host_parts[-2:]) if len(host_parts) >= 2 else hostname

        # Run all 15 checks
        checks: List[Tuple[int, str]] = [
            self._check_ip_hostname(hostname),
            self._check_suspicious_tld(hostname),
            self._check_phishing_keywords(url_lower),
            self._check_brand_spoofing(url_lower, domain),
            self._check_subdomain_depth(hostname),
            self._check_url_length(url),
            self._check_domain_length(hostname),
            self._check_hyphen_count(hostname),
            self._check_digit_ratio(hostname),
            self._check_shannon_entropy(hostname),
            self._check_non_standard_port(parsed.netloc),
            self._check_double_slash_redirect(path),
            self._check_url_encoding(url),
            self._check_query_length(query),
            self._check_path_depth(path),
        ]

        for points, signal in checks:
            if points > 0:
                raw_score += points
                signals.append(signal)

        # Normalize: raw_score / 135 * 100, capped at 100
        normalized = min(round(raw_score / MAX_RAW_SCORE * 100), 100)

        return HeuristicResult(
            score=normalized,
            signals=signals,
            raw_score=raw_score,
        )

    # ── 15 Individual Signal Checks ──────────────────────────────────

    def _check_ip_hostname(self, hostname: str) -> Tuple[int, str]:
        """Signal 1: IP address as hostname (25 points)."""
        if self._re_ip_hostname.match(hostname):
            return 25, "IP address as hostname"
        return 0, ""

    def _check_suspicious_tld(self, hostname: str) -> Tuple[int, str]:
        """Signal 2: Suspicious/cheap TLD (20 points)."""
        for tld in self._suspicious_tlds:
            if hostname.endswith(tld):
                return 20, f"Suspicious TLD ({tld})"
        return 0, ""

    def _check_phishing_keywords(self, url_lower: str) -> Tuple[int, str]:
        """Signal 3: Phishing keywords in URL (15 points)."""
        matches = self._re_phishing_keywords.findall(url_lower)
        if matches:
            unique = set(m.lower() for m in matches)
            return 15, f"Phishing keywords: {', '.join(sorted(unique))}"
        return 0, ""

    def _check_brand_spoofing(self, url_lower: str, domain: str) -> Tuple[int, str]:
        """Signal 4: Brand name in URL but wrong domain (15 points)."""
        matches = self._re_brands.findall(url_lower)
        for brand_match in matches:
            brand = brand_match.lower()
            legit_domains = self._brand_legitimate_domains.get(brand, frozenset())
            # Check if the domain IS the legitimate brand domain
            if domain not in legit_domains and f"www.{domain}" not in legit_domains:
                return 15, f"Brand spoofing: '{brand}' on non-brand domain"
        return 0, ""

    def _check_subdomain_depth(self, hostname: str) -> Tuple[int, str]:
        """Signal 5: Excessive subdomains >= 3 (10 points)."""
        parts = hostname.split(".")
        subdomain_count = max(0, len(parts) - 2)
        if subdomain_count >= 3:
            return 10, f"Excessive subdomains ({subdomain_count})"
        return 0, ""

    def _check_url_length(self, url: str) -> Tuple[int, str]:
        """Signal 6: URL length > 100 chars (5 points)."""
        if len(url) > 100:
            return 5, f"Long URL ({len(url)} chars)"
        return 0, ""

    def _check_domain_length(self, hostname: str) -> Tuple[int, str]:
        """Signal 7: Domain length > 30 chars (5 points)."""
        if len(hostname) > 30:
            return 5, f"Long domain ({len(hostname)} chars)"
        return 0, ""

    def _check_hyphen_count(self, hostname: str) -> Tuple[int, str]:
        """Signal 8: Hyphen count >= 3 in domain (5 points)."""
        count = hostname.count("-")
        if count >= 3:
            return 5, f"Excessive hyphens in domain ({count})"
        return 0, ""

    def _check_digit_ratio(self, hostname: str) -> Tuple[int, str]:
        """Signal 9: Digit ratio in domain > 0.3 (5 points)."""
        if not hostname:
            return 0, ""
        digits = sum(1 for c in hostname if c.isdigit())
        ratio = digits / len(hostname)
        if ratio > 0.3:
            return 5, f"High digit ratio in domain ({ratio:.2f})"
        return 0, ""

    def _check_shannon_entropy(self, hostname: str) -> Tuple[int, str]:
        """Signal 10: High Shannon entropy > 3.5 (5 points)."""
        if not hostname:
            return 0, ""
        length = len(hostname)
        freq: dict[str, int] = {}
        for c in hostname:
            freq[c] = freq.get(c, 0) + 1
        entropy = -sum(
            (count / length) * math.log2(count / length)
            for count in freq.values()
            if count > 0
        )
        if entropy > 3.5:
            return 5, f"High entropy domain ({entropy:.2f})"
        return 0, ""

    def _check_non_standard_port(self, netloc: str) -> Tuple[int, str]:
        """Signal 11: Non-standard port in URL (5 points)."""
        match = self._re_non_standard_port.search(netloc)
        if match:
            port = int(match.group(1))
            if port not in self._standard_ports:
                return 5, f"Non-standard port (:{port})"
        return 0, ""

    def _check_double_slash_redirect(self, path: str) -> Tuple[int, str]:
        """Signal 12: Double slash redirect in path (5 points)."""
        if self._re_double_slash.search(path):
            return 5, "Double-slash redirect in path"
        return 0, ""

    def _check_url_encoding(self, url: str) -> Tuple[int, str]:
        """Signal 13: URL-encoded characters > 5 (5 points)."""
        encoded_chars = self._re_url_encoded.findall(url)
        if len(encoded_chars) > 5:
            return 5, f"Excessive URL encoding ({len(encoded_chars)} encoded chars)"
        return 0, ""

    def _check_query_length(self, query: str) -> Tuple[int, str]:
        """Signal 14: Query string length > 200 (3 points)."""
        if len(query) > 200:
            return 3, f"Long query string ({len(query)} chars)"
        return 0, ""

    def _check_path_depth(self, path: str) -> Tuple[int, str]:
        """Signal 15: Path depth > 6 levels (2 points)."""
        segments = [s for s in path.split("/") if s]
        if len(segments) > 6:
            return 2, f"Deep path ({len(segments)} levels)"
        return 0, ""


# ── Legacy compatibility wrapper ─────────────────────────────────────
_default_scorer = HeuristicScorer()


def analyze_url(url: str) -> dict:
    """
    Legacy-compatible wrapper around HeuristicScorer.
    Returns dict with 'score', 'flags', 'is_suspicious' for backward compat.
    """
    result = _default_scorer.score(url)
    return {
        "score": result.score,
        "flags": result.signals,
        "is_suspicious": result.score >= 40,
        "raw_score": result.raw_score,
    }


# ── Benchmark (run directly to test latency) ─────────────────────────
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/admin/login",
        "https://paypal-secure-login.xyz/verify/account?id=12345",
        "https://a.b.c.d.evil.com/login/secure/update/verify",
        "https://secure-login-bank-now.tk:9999/path/a/b/c/d/e/f/g.php",
        "http://xn--pypal-4ve.com/signin?token=%2F%40%3A%20%2F%40%3A%20extra&" + "a" * 200,
        "https://www.amazon.com/dp/B0something",
        "https://microsft-l0gin-verfy.ga/account/suspended//evil.com/reset",
    ]

    scorer = HeuristicScorer()
    print("=" * 70)
    print("PhishGuard Tier 2 — Heuristic Benchmark")
    print("=" * 70)

    times: list[float] = []
    for url in test_urls:
        start = time.perf_counter()
        result = scorer.score(url)
        elapsed_us = (time.perf_counter() - start) * 1_000_000

        times.append(elapsed_us)
        action = "BLOCK" if result.score >= 80 else "→ Tier 3"
        print(f"\n  URL: {url[:80]}...")
        print(f"  Score: {result.score}/100 (raw {result.raw_score}/{MAX_RAW_SCORE}) → {action}")
        if result.signals:
            for sig in result.signals:
                print(f"    ⚡ {sig}")
        print(f"  Latency: {elapsed_us:.0f}µs")

    print("\n" + "=" * 70)
    print(f"  Avg latency: {sum(times)/len(times):.0f}µs")
    print(f"  Max latency: {max(times):.0f}µs")
    print(f"  Target: < 2000µs (2ms)")
    print(f"  Result: {'✅ PASS' if max(times) < 2000 else '❌ FAIL'}")
    print("=" * 70)
