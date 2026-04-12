# ============================================================
# PhishGuard AI - data_collector.py
# Downloads real phishing + legitimate URL datasets.
#
# Data sources (from architecture doc 2.4):
#   Phishing:   PhishTank API → OpenPhish fallback (2,000-60,000 URLs)
#   Legitimate: TRANCO Top-10K (known safe domains)
#
# WHERE TO RUN: Google Colab OR your laptop (either works)
# HOW TO RUN:   python data_collector.py
# OUTPUT:
#   data/phishing_urls.txt   (~2000-60000 verified phishing URLs)
#   data/legitimate_urls.txt (~10000 known safe domains)
# TIME: ~2-5 minutes depending on internet speed
# ============================================================

import os
import csv
import requests
from pathlib import Path

DATA_DIR   = Path("data")
PHISH_OUT  = DATA_DIR / "phishing_urls.txt"
LEGIT_OUT  = DATA_DIR / "legitimate_urls.txt"
DATA_DIR.mkdir(exist_ok=True)


def download_phishtank() -> int:
    """Download verified phishing URLs from PhishTank (free, no API key needed)."""
    print("Downloading phishing URLs from PhishTank...")
    try:
        r = requests.get(
            "https://data.phishtank.com/data/online-valid.csv",
            headers={"User-Agent": "phishguard-research/1.0"},
            timeout=60, stream=True
        )
        r.raise_for_status()
        urls = []
        reader = csv.DictReader(r.text.splitlines())
        for row in reader:
            u = row.get('url', '').strip()
            if u and u.startswith('http'):
                urls.append(u)
        with open(PHISH_OUT, 'w') as f:
            f.write('\n'.join(urls))
        print(f"  Saved {len(urls)} phishing URLs")
        return len(urls)
    except Exception as e:
        print(f"  PhishTank failed ({e}), trying OpenPhish...")
        return download_openphish()


def download_openphish() -> int:
    """Fallback: OpenPhish free feed (~2000 active phishing URLs)."""
    try:
        r = requests.get("https://openphish.com/feed.txt", timeout=30)
        r.raise_for_status()
        urls = [l.strip() for l in r.text.splitlines()
                if l.strip().startswith('http')]
        with open(PHISH_OUT, 'w') as f:
            f.write('\n'.join(urls))
        print(f"  OpenPhish: saved {len(urls)} URLs")
        return len(urls)
    except Exception as e:
        print(f"  OpenPhish also failed: {e}")
        print("  Using hardcoded sample phishing URLs for testing...")
        return use_sample_phishing()


def use_sample_phishing() -> int:
    """Last resort: sample phishing-style URLs for testing the pipeline."""
    samples = [
        "http://paypa1-secure-verify.xyz/login",
        "http://amazon-account-suspended.tk/verify",
        "http://secure-banking-login.cf/account",
        "http://192.168.1.100/paypal/login",
        "http://microsoft-support-alert.ml/update",
        "http://chase-bank-verify-account.gq/secure",
        "http://login.secure.update.verify.bank.xyz/account",
        "http://signin-verify-account-suspended-alert.com/login",
    ]
    with open(PHISH_OUT, 'w') as f:
        f.write('\n'.join(samples))
    print(f"  Saved {len(samples)} sample phishing URLs")
    return len(samples)


def download_tranco() -> int:
    """Download legitimate domains from TRANCO top-1M list (top 10K)."""
    print("Downloading legitimate URLs from TRANCO...")
    try:
        meta = requests.get(
            "https://tranco-list.eu/api/lists/date/latest", timeout=15
        )
        list_id = meta.json().get('list_id', 'daily-HY2Y')
        print(f"  TRANCO list ID: {list_id}")

        r = requests.get(
            f"https://tranco-list.eu/download/{list_id}/10000",
            timeout=60
        )
        r.raise_for_status()

        domains = []
        for line in r.text.splitlines():
            parts = line.strip().split(',')
            if len(parts) >= 2 and parts[1].strip():
                domains.append(f"https://{parts[1].strip()}")

        with open(LEGIT_OUT, 'w') as f:
            f.write('\n'.join(domains))
        print(f"  Saved {len(domains)} legitimate URLs")
        return len(domains)

    except Exception as e:
        print(f"  TRANCO failed ({e}), using fallback list...")
        return use_fallback_legit()


def use_fallback_legit() -> int:
    """Fallback: known-good top sites."""
    sites = [
        "https://google.com","https://youtube.com","https://facebook.com",
        "https://amazon.com","https://wikipedia.org","https://twitter.com",
        "https://instagram.com","https://linkedin.com","https://microsoft.com",
        "https://apple.com","https://github.com","https://stackoverflow.com",
        "https://reddit.com","https://netflix.com","https://paypal.com",
        "https://ebay.com","https://yahoo.com","https://bing.com",
        "https://adobe.com","https://dropbox.com","https://zoom.us",
        "https://slack.com","https://spotify.com","https://twitch.tv",
        "https://office.com","https://live.com","https://outlook.com",
        "https://wordpress.com","https://medium.com","https://quora.com",
    ]
    with open(LEGIT_OUT, 'w') as f:
        f.write('\n'.join(sites))
    print(f"  Saved {len(sites)} fallback legitimate URLs")
    return len(sites)


if __name__ == '__main__':
    print("=" * 50)
    print("PhishGuard Data Collector")
    print("=" * 50)
    p = download_phishtank()
    l = download_tranco()
    print(f"\nDone!")
    print(f"  Phishing: {p} URLs  →  {PHISH_OUT}")
    print(f"  Legitimate: {l} URLs  →  {LEGIT_OUT}")
    print("\nNEXT STEP: python gnn/train_gnn.py")
