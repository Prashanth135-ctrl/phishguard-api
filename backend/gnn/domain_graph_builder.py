# ============================================================
# PhishGuard AI - gnn/domain_graph_builder.py
# Builds a graph of domain relationships.
# Nodes = domains, Edges = shared IP / suspicious TLD
#
# From architecture doc 3.4:
#   12-dimensional feature vector per domain node
#   Graph edges when domains share IP or suspicious TLD
# ============================================================

from __future__ import annotations

import socket
import re
import math
from urllib.parse import urlparse

# ── Feature extraction: 12 numbers that describe a domain ────────────────────

def shannon_entropy(s: str) -> float:
    """
    Measure randomness of a string using Shannon entropy.
    High entropy = looks random = suspicious.
    Feature #4 in architecture doc table 3.4.
    """
    if not s:
        return 0.0
    prob = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in prob if p > 0)

SUSPICIOUS_TLDS = {
    '.xyz', '.tk', '.ml', '.ga', '.cf', '.gq', '.top',
    '.zip', '.click', '.pw', '.cc', '.biz', '.info'
}

PHISHING_KEYWORDS = [
    'login', 'secure', 'verify', 'account', 'update', 'confirm',
    'banking', 'paypal', 'signin', 'password', 'suspend', 'alert'
]

def extract_domain_features(url: str) -> list:
    """
    Extract 12 numerical features from a URL.
    These are used as node features in the GNN.

    Feature vector (from architecture doc 3.4):
      #1  URL length (normalized)       [0, 1]
      #2  Domain length                 [0, 1]
      #3  Subdomain count               [0, 1]
      #4  Shannon entropy               [0, 1]
      #5  Digit ratio in domain         [0, 1]
      #6  Hyphen count                  [0, 1]
      #7  Phishing keyword hits         [0, 1]
      #8  Suspicious TLD                {0, 1}
      #9  IP as hostname                {0, 1}
      #10 Uses HTTPS                    {0, 1}
      #11 Path depth                    [0, 1]
      #12 Query string length           [0, 1]
    """
    features = []
    try:
        parsed = urlparse(url if url.startswith('http') else 'http://' + url)
        host   = parsed.hostname or url
        path   = parsed.path.lower()
        full   = url.lower()

        # 1. URL length (normalized 0-1)
        features.append(min(len(url) / 200.0, 1.0))

        # 2. Domain length
        features.append(min(len(host) / 50.0, 1.0))

        # 3. Number of subdomains
        parts = host.split('.')
        features.append(min((len(parts) - 2) / 5.0, 1.0))

        # 4. Shannon entropy of domain (how random it looks)
        features.append(shannon_entropy(host) / 5.0)

        # 5. Ratio of digits in domain
        digit_ratio = sum(c.isdigit() for c in host) / max(len(host), 1)
        features.append(digit_ratio)

        # 6. Number of hyphens
        features.append(min(host.count('-') / 5.0, 1.0))

        # 7. Suspicious keyword matches
        kw_hits = sum(1 for k in PHISHING_KEYWORDS if k in full)
        features.append(min(kw_hits / 5.0, 1.0))

        # 8. Suspicious TLD (1.0 = yes, 0.0 = no)
        tld = '.' + host.split('.')[-1] if '.' in host else ''
        features.append(1.0 if tld in SUSPICIOUS_TLDS else 0.0)

        # 9. IP address as host (1.0 = yes)
        is_ip = bool(re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host))
        features.append(1.0 if is_ip else 0.0)

        # 10. Uses HTTPS (1.0 = yes, safer)
        features.append(1.0 if url.startswith('https') else 0.0)

        # 11. Path depth (slashes)
        features.append(min(path.count('/') / 6.0, 1.0))

        # 12. Query string length
        qs = parsed.query or ''
        features.append(min(len(qs) / 100.0, 1.0))

    except Exception:
        features = [0.0] * 12

    # Ensure exactly 12 features
    features = features[:12] + [0.0] * max(0, 12 - len(features))
    return features


def resolve_ip(domain: str) -> str | None:
    """Get the IP address for a domain. Used to find shared hosting."""
    try:
        clean = domain.split('/')[0].replace('www.', '')
        return socket.gethostbyname(clean)
    except Exception:
        return None


def get_domain_from_url(url: str) -> str:
    """Extract root domain from a URL. E.g. https://login.paypal.com → paypal.com"""
    try:
        h = urlparse(url if url.startswith('http') else 'http://' + url).hostname or url
        parts = h.split('.')
        return '.'.join(parts[-2:]) if len(parts) >= 2 else h
    except Exception:
        return url


def build_domain_graph(urls: list) -> dict:
    """
    Build a graph from a list of URLs.
    Returns: { nodes, edges, features, node_count, edge_count }

    Edges are created when two domains (from architecture doc 3.4):
    - Share the same IP address (same server = same criminal infrastructure)
    - Share a suspicious TLD (correlated threat actors)
    """
    nodes     = list(set(get_domain_from_url(u) for u in urls))
    node_idx  = {n: i for i, n in enumerate(nodes)}
    features  = [extract_domain_features(n) for n in nodes]
    edges     = []

    # Shared IP edges
    ip_map: dict = {}
    for n in nodes:
        ip = resolve_ip(n)
        if ip:
            ip_map.setdefault(ip, []).append(node_idx[n])

    for ip, idxs in ip_map.items():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                edges.append([idxs[i], idxs[j]])
                edges.append([idxs[j], idxs[i]])

    # Shared suspicious TLD edges
    tld_map: dict = {}
    for n, idx in node_idx.items():
        tld = '.' + n.split('.')[-1] if '.' in n else ''
        if tld in SUSPICIOUS_TLDS:
            tld_map.setdefault(tld, []).append(idx)

    for tld, idxs in tld_map.items():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                edges.append([idxs[i], idxs[j]])
                edges.append([idxs[j], idxs[i]])

    return {
        'nodes':      nodes,
        'edges':      edges if edges else [[0, 0]],
        'features':   features,
        'node_count': len(nodes),
        'edge_count': len(edges)
    }
