"""
Chainabuse BTC address scraper using Playwright with session persistence.

Usage:
    # First run — opens browser for manual login:
    python src/chainabuse_scraper.py --login

    # Subsequent runs — uses saved cookies:
    python src/chainabuse_scraper.py --max-pages 18000

    # Resume from a specific page:
    python src/chainabuse_scraper.py --start-page 5000 --max-pages 18000
"""

import argparse
import asyncio
import json
import os
import re
import time
from datetime import datetime

import pandas as pd

# Paths
DEFAULT_OUTPUT = "data/raw/chainabuse/chainabuse_scraped.csv"
DEFAULT_CHECKPOINT = "data/raw/chainabuse/chainabuse_checkpoint.csv"
DEFAULT_COOKIES = "data/raw/chainabuse/chainabuse_cookies.json"

BTC_PATTERN = re.compile(r"^[13][a-km-zA-HJ-NP-Z1-9]{25,34}$|^bc1[a-z0-9]{39,87}$")


def save_results(all_addresses, path, reason="manual"):
    """Save collected addresses to CSV."""
    if not all_addresses:
        print(f"  Nothing to save ({reason})")
        return pd.DataFrame()

    df = pd.DataFrame(all_addresses).drop_duplicates(subset=["address"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved {len(df):,} unique addresses -> {path}  ({reason})")
    return df


async def login_and_save_cookies(cookie_path):
    """Open browser for manual login, save cookies for reuse."""
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(viewport={"width": 1920, "height": 1080})
        page = await context.new_page()

        print("Opening Chainabuse...")
        await page.goto("https://chainabuse.com/chain/BTC?page=0", timeout=60000)

        input("\nPlease LOG IN in the browser, then press Enter here...")

        cookies = await context.cookies()
        os.makedirs(os.path.dirname(cookie_path), exist_ok=True)
        with open(cookie_path, "w") as f:
            json.dump(cookies, f)
        print(f"Session saved to {cookie_path}")

        await browser.close()


async def scrape_with_cookies(
    cookie_path,
    output_path,
    checkpoint_path,
    start_page=0,
    max_pages=18220,
    delay_seconds=2,
    checkpoint_every=50,
):
    """Scrape Chainabuse using saved cookies."""
    from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout

    if not os.path.exists(cookie_path):
        print(f"No saved cookies at {cookie_path}")
        print("Run with --login first.")
        return

    all_addresses = []
    last_page = start_page
    consecutive_errors = 0
    browser = None

    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context()

            with open(cookie_path, "r") as f:
                cookies = json.load(f)
            await context.add_cookies(cookies)

            page = await context.new_page()
            print(f"Starting scrape from page {start_page} to {max_pages}")
            print(f"Checkpointing every {checkpoint_every} pages\n")

            for page_num in range(start_page, max_pages):
                last_page = page_num
                try:
                    url = f"https://chainabuse.com/chain/BTC?page={page_num}"
                    await page.goto(url, timeout=30000)
                    await page.wait_for_load_state("networkidle", timeout=15000)

                    content = await page.content()
                    words = content.split()

                    page_addresses = []
                    for word in words:
                        clean = word.strip('",<>{}[]()/')
                        if BTC_PATTERN.match(clean):
                            page_addresses.append(
                                {
                                    "address": clean,
                                    "page": page_num,
                                    "scraped_at": datetime.now().isoformat(),
                                }
                            )

                    all_addresses.extend(page_addresses)
                    consecutive_errors = 0

                    if page_num % 10 == 0:
                        unique = len(set(a["address"] for a in all_addresses))
                        print(
                            f"  Page {page_num:,}: {len(page_addresses)} addrs "
                            f"(total unique: {unique:,})"
                        )

                except PlaywrightTimeout:
                    consecutive_errors += 1
                    print(f"  Timeout on page {page_num} (error #{consecutive_errors})")
                    if consecutive_errors >= 5:
                        print("  Too many consecutive errors, saving and stopping.")
                        break

                except Exception as e:
                    consecutive_errors += 1
                    print(f"  Error on page {page_num}: {e}")
                    if consecutive_errors >= 5:
                        break

                # Checkpoint
                if page_num > 0 and page_num % checkpoint_every == 0:
                    save_results(all_addresses, checkpoint_path, f"checkpoint p{page_num}")

                await asyncio.sleep(delay_seconds)

        except KeyboardInterrupt:
            print("\nInterrupted by user.")
        finally:
            save_results(all_addresses, output_path, f"final (last page: {last_page})")
            if browser:
                await browser.close()


def merge_csvs(folder, output_path):
    """Merge all chainabuse_*.csv files in a folder."""
    import glob

    files = sorted(glob.glob(os.path.join(folder, "chainabuse_*.csv")))
    if not files:
        print(f"No chainabuse_*.csv files found in {folder}")
        return

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}: {e}")

    merged = pd.concat(dfs, ignore_index=True)
    dedup = merged.drop_duplicates(subset=["address"], keep="first").reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dedup.to_csv(output_path, index=False)
    print(f"Merged {len(files)} files -> {len(dedup):,} unique addresses -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Chainabuse BTC address scraper")
    parser.add_argument("--login", action="store_true", help="Open browser for login")
    parser.add_argument("--start-page", type=int, default=0)
    parser.add_argument("--max-pages", type=int, default=18220)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--cookies", default=DEFAULT_COOKIES)
    parser.add_argument("--merge-folder", help="Merge all CSVs in folder instead of scraping")
    args = parser.parse_args()

    if args.merge_folder:
        merge_csvs(args.merge_folder, args.output)
    elif args.login:
        asyncio.run(login_and_save_cookies(args.cookies))
    else:
        asyncio.run(
            scrape_with_cookies(
                cookie_path=args.cookies,
                output_path=args.output,
                checkpoint_path=DEFAULT_CHECKPOINT,
                start_page=args.start_page,
                max_pages=args.max_pages,
                delay_seconds=args.delay,
            )
        )


if __name__ == "__main__":
    main()
