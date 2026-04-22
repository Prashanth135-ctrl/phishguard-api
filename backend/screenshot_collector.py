# ============================================================
# PhishGuard AI - screenshot_collector.py
# Batch screenshot capture for CNN training data generation.
#
# Uses Playwright async API with 10 concurrent captures.
# Blocks fonts, media, video for 60-70% speedup.
# Saves PNG named by URL SHA256 hash.
# ============================================================

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("phishguard.screenshot_collector")

BACKEND_DIR = Path(__file__).parent
DATA_DIR = BACKEND_DIR / "data"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"


def url_to_filename(url: str) -> str:
    """Convert URL to safe filename using SHA256 hash."""
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"{url_hash}.png"


async def capture_single(
    url: str,
    save_dir: Path,
    semaphore: asyncio.Semaphore,
    browser,
) -> bool:
    """Capture a single screenshot with concurrency limiting."""
    async with semaphore:
        filename = url_to_filename(url)
        filepath = save_dir / filename

        # Skip if already captured
        if filepath.exists():
            return True

        try:
            page = await browser.new_page(
                viewport={"width": 1280, "height": 800},
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
            )

            # Block heavy resources for speed
            await page.route(
                "**/*.{woff,woff2,ttf,eot,mp4,webm,ogg,avi,mp3,wav,flac}",
                lambda route: route.abort(),
            )

            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=10000,
            )

            # Brief wait for rendering
            await asyncio.sleep(0.5)

            screenshot = await page.screenshot(type="png")
            filepath.write_bytes(screenshot)

            await page.close()
            return True

        except Exception as e:
            logger.debug(f"Screenshot failed for {url}: {e}")
            try:
                await page.close()
            except Exception:
                pass
            return False


async def batch_capture(
    urls: List[str],
    save_dir: Path,
    concurrency: int = 10,
    label: str = "urls",
) -> int:
    """
    Capture screenshots for a batch of URLs concurrently.
    Returns count of successful captures.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        from playwright.async_api import async_playwright
    except ImportError:
        logger.error("Playwright not installed. Run: pip install playwright && playwright install chromium")
        return 0

    semaphore = asyncio.Semaphore(concurrency)
    success_count = 0

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)

        tasks = [
            capture_single(url, save_dir, semaphore, browser)
            for url in urls
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if result is True:
                success_count += 1
            if (i + 1) % 50 == 0:
                logger.info(f"   {label}: {i+1}/{len(urls)} processed ({success_count} captured)")

        await browser.close()

    logger.info(f"   {label}: {success_count}/{len(urls)} screenshots captured")
    return success_count


async def collect_training_screenshots(
    phish_count: int = 10,
    legit_count: int = 10,
) -> None:
    """Collect screenshots for CNN training."""
    from data_collector import download_phishtank, download_tranco

    phishing_dir = SCREENSHOTS_DIR / "phishing"
    legitimate_dir = SCREENSHOTS_DIR / "legitimate"

    # Download URL lists
    print("📥 Loading URL lists...")
    phish_urls = download_phishtank(max_urls=phish_count)[:phish_count]
    legit_urls = download_tranco(n=legit_count)[:legit_count]

    print(f"\n📸 Capturing phishing screenshots ({len(phish_urls)} URLs)...")
    phish_success = await batch_capture(phish_urls, phishing_dir, label="Phishing")

    print(f"\n📸 Capturing legitimate screenshots ({len(legit_urls)} URLs)...")
    legit_success = await batch_capture(legit_urls, legitimate_dir, label="Legitimate")

    print(f"\n✅ Screenshots collected:")
    print(f"   Phishing:   {phish_success}/{len(phish_urls)}")
    print(f"   Legitimate: {legit_success}/{len(legit_urls)}")
    print(f"   Saved to:   {SCREENSHOTS_DIR}")


def main() -> None:
    print("=" * 60)
    print("PhishGuard AI — Screenshot Collection")
    print("=" * 60)

    asyncio.run(collect_training_screenshots())

    print("=" * 60)


if __name__ == "__main__":
    main()
