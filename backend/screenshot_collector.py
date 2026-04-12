# ============================================================
# PhishGuard AI - screenshot_collector.py
# Takes screenshots of phishing + legitimate websites
# to build the training dataset for the CNN model.
#
# Training data requirements (from architecture doc 2.4):
#   Phishing Screenshots:   300+ per class (from PhishTank URLs)
#   Legitimate Screenshots: 300+ per class (from TRANCO domains)
#
# Screenshot parameters match visual_analyzer.py (doc 2.3):
#   Viewport:    1280×800
#   Timeout:     8s per page
#   Wait:        domcontentloaded
#   Blocked:     fonts, media, video, pdf
#
# WHERE TO RUN: Google Colab (recommended) or your laptop
# HOW TO RUN:   python screenshot_collector.py
# OUTPUT:
#   data/screenshots/phishing/    (300+ images)
#   data/screenshots/legitimate/  (300+ images)
# TIME: ~30-60 minutes (visits 600+ websites)
# ============================================================

import asyncio
import os
from pathlib import Path

PHISH_FILE    = "data/phishing_urls.txt"
LEGIT_FILE    = "data/legitimate_urls.txt"
OUT_DIR       = Path("data/screenshots")
MAX_PER_CLASS = 300   # Reduce to 100 for a quick test
TIMEOUT_MS    = 8000  # 8 seconds per page

(OUT_DIR / "phishing").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "legitimate").mkdir(parents=True, exist_ok=True)


async def take_screenshot(page, url: str, save_path: str) -> bool:
    """Take a single screenshot. Returns True on success."""
    try:
        await page.goto(url, timeout=TIMEOUT_MS, wait_until="domcontentloaded")
        await page.screenshot(path=save_path, full_page=False)
        return True
    except Exception:
        return False


async def collect(urls_file: str, class_name: str, max_count: int):
    """Collect screenshots for a single class (phishing or legitimate)."""
    save_dir = OUT_DIR / class_name
    existing = len(list(save_dir.glob("*.png")))

    if existing >= max_count:
        print(f"  {class_name}: already have {existing} screenshots, skipping")
        return

    with open(urls_file) as f:
        urls = [l.strip() for l in f
                if l.strip().startswith('http')][:max_count * 3]

    # Import here so the error is clear if playwright isn't installed
    from playwright.async_api import async_playwright

    collected = existing
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1280, "height": 800},
            ignore_https_errors=True,
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = await context.new_page()
        # Block heavy resources to speed up loading
        await page.route(
            "**/*.{woff,woff2,ttf,mp4,mp3,wav,pdf}",
            lambda route: route.abort()
        )

        for i, url in enumerate(urls):
            if collected >= max_count:
                break
            save_path = str(save_dir / f"{class_name}_{collected:04d}.png")
            ok = await take_screenshot(page, url, save_path)
            if ok:
                collected += 1
            if (i + 1) % 25 == 0:
                print(f"  {class_name}: {collected}/{max_count} screenshots")

        await browser.close()
    print(f"  {class_name}: finished with {collected} screenshots")


async def main():
    print("=" * 50)
    print("PhishGuard Screenshot Collector")
    print("=" * 50)

    if not os.path.exists(PHISH_FILE):
        print("ERROR: data/phishing_urls.txt not found.")
        print("Run: python data_collector.py  first!")
        return

    print(f"\nCollecting phishing screenshots (max {MAX_PER_CLASS})...")
    await collect(PHISH_FILE, "phishing", MAX_PER_CLASS)

    print(f"\nCollecting legitimate screenshots (max {MAX_PER_CLASS})...")
    await collect(LEGIT_FILE, "legitimate", MAX_PER_CLASS)

    total = sum(len(list((OUT_DIR / c).glob("*.png")))
                for c in ["phishing", "legitimate"])
    print(f"\nDone! Total screenshots: {total}")
    print("\nNEXT STEP: python cnn/train_cnn.py")


if __name__ == '__main__':
    asyncio.run(main())
