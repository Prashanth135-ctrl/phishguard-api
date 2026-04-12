# ============================================================
# PhishGuard AI - cnn/screenshot_hasher.py
# Compares webpage screenshots against known brand pages.
# If a page LOOKS like PayPal but the URL is wrong → phishing!
# No AI needed — pure math (perceptual hashing).
#
# Used in Tier 4 for brand_boost:
#   brand_boost = 0.25 if impersonation detected (doc 3.3)
#   brand_boost = 0.00 otherwise
# ============================================================

from PIL import Image
import io
import json
import os

HASH_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brand_hashes.json")


def phash(img: Image.Image, hash_size: int = 16) -> int:
    """
    Compute perceptual hash of an image.
    Two visually similar images will have similar hash values.
    """
    img    = img.convert('L').resize((hash_size, hash_size), Image.LANCZOS)
    pixels = list(img.getdata())
    avg    = sum(pixels) / len(pixels)
    bits   = ''.join('1' if p > avg else '0' for p in pixels)
    return int(bits, 2)


def hamming_distance(h1: int, h2: int) -> int:
    """Count how many bits differ between two hashes. 0 = identical, 256 = completely different."""
    return bin(h1 ^ h2).count('1')


def screenshot_to_phash(screenshot_bytes: bytes):
    """Convert screenshot bytes to a perceptual hash."""
    try:
        img = Image.open(io.BytesIO(screenshot_bytes))
        return phash(img)
    except Exception:
        return None


def load_brand_db() -> dict:
    """Load database of known brand screenshot hashes."""
    if os.path.exists(HASH_DB_PATH):
        with open(HASH_DB_PATH) as f:
            return json.load(f)
    return {}


def save_brand_db(db: dict):
    """Persist brand hash database to disk."""
    with open(HASH_DB_PATH, 'w') as f:
        json.dump(db, f, indent=2)


def register_brand(brand_name: str, domain: str, screenshot_bytes: bytes) -> bool:
    """
    Add a legitimate brand's screenshot to the database.
    Call this manually for each brand you want to protect.
    """
    h = screenshot_to_phash(screenshot_bytes)
    if h is None:
        return False
    db = load_brand_db()
    db[brand_name] = {"domain": domain, "hash": str(h)}
    save_brand_db(db)
    print(f"[PhishGuard] Registered brand: {brand_name} ({domain})")
    return True


def check_brand_impersonation(screenshot_bytes: bytes, url: str,
                               similarity_threshold: int = 10) -> dict:
    """
    Compare a webpage screenshot against all known brand screenshots.

    similarity_threshold: Hamming distance threshold.
    Lower = stricter (fewer false positives, might miss some).
    Higher = looser (catches more, but may flag legitimate sites).
    10 is a good starting point.

    Returns a dict with impersonation_detected and details.

    If impersonation is detected, Tier 4 adds brand_boost = 0.25
    to the final ensemble score (from architecture doc 3.3).
    """
    page_hash = screenshot_to_phash(screenshot_bytes)
    if page_hash is None:
        return {"impersonation_detected": False, "reason": "hash_failed"}

    db        = load_brand_db()
    url_lower = url.lower()

    for brand, entry in db.items():
        stored_hash      = int(entry["hash"])
        distance         = hamming_distance(page_hash, stored_hash)
        legitimate_domain = entry["domain"]

        if distance <= similarity_threshold:
            # This page looks visually similar to a known brand
            if legitimate_domain not in url_lower:
                # But the URL doesn't match the real brand domain
                return {
                    "impersonation_detected": True,
                    "impersonated_brand":     brand,
                    "legitimate_domain":      legitimate_domain,
                    "visual_similarity":      round(1 - distance / 256, 3),
                    "hamming_distance":       distance
                }
            else:
                return {
                    "impersonation_detected": False,
                    "matched_brand":          brand,
                    "note":                   "legitimate site"
                }

    return {"impersonation_detected": False, "reason": "no_brand_match"}
