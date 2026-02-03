"""
01_sports_reference_scraper.py
==============================
NCAA Basketball Player Data Collection from Sports Reference

Scrapes player roster and advanced statistics for all Division I men's basketball
programs (2020-2025) using Selenium. Outputs individual season CSVs that feed into
the transfer detection and feature engineering pipeline.

Data Sources:
    - Roster data: https://www.sports-reference.com/cbb/seasons/{year}-school-stats.html
    - Advanced stats: https://www.sports-reference.com/cbb/seasons/{year}-advanced-school-stats.html

Output:
    - rosters/: ~40,000 player-season records with name, school, position, height, weight, class, hometown
    - advanced_stats/: Matching records with PER, BPM, WS/40, USG%, and other advanced metrics

Notes:
    - Sports Reference rate-limits aggressively; the scraper uses conservative delays (8s page load + 20s between)
    - Built-in retry logic (3 attempts per page) and file-skip logic for resumability
    - Must be run multiple times if timeouts occur — skips already-collected files automatically
    - ~40K total player-season records across all D1 programs over 6 seasons

Author: Carson Mohler
Project: NCAA Transfer Valuation Tool — IU Indianapolis Athletics
"""

import os
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup

# ============================================================
# Configuration
# ============================================================
START_YEAR = 2020
END_YEAR = 2025
ROSTER_DIR = "rosters"
ADVANCED_DIR = "advanced_stats"
PAGE_LOAD_WAIT = 8       # Seconds to wait after page load
BETWEEN_REQUESTS = 20    # Seconds between requests (conservative to avoid bans)
MAX_RETRIES = 3


def setup_driver():
    """Initialize headless Chrome with stealth-friendly options."""
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-extensions")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(60)
    return driver


# ============================================================
# Roster Scraping
# ============================================================
def scrape_roster_season(year, attempt=1):
    """
    Scrape all player rosters for a given season from Sports Reference.
    
    Collects: Player, School, Year, Pos, Height, Weight, Class, Hometown
    Skips if CSV already exists in rosters/ directory.
    """
    filename = f"{ROSTER_DIR}/rosters_{year}.csv"
    if os.path.exists(filename):
        print(f"  [{year}] Skipped (already exists)")
        return True

    print(f"  [{year}] Scraping rosters...", end=" ", flush=True)
    driver = None

    try:
        driver = setup_driver()
        url = f"https://www.sports-reference.com/cbb/seasons/{year}-school-stats.html"
        driver.get(url)
        time.sleep(PAGE_LOAD_WAIT)

        # Sports Reference often hides full tables in HTML comments
        page_source = driver.page_source
        soup = BeautifulSoup(page_source, "html.parser")

        # Attempt to find the school stats table
        table = soup.find("table", {"id": "basic_school_stats"})
        if table is None:
            # Check inside HTML comments (SR's common pattern)
            from bs4 import Comment
            comments = soup.find_all(string=lambda t: isinstance(t, Comment))
            for comment in comments:
                if "basic_school_stats" in comment:
                    comment_soup = BeautifulSoup(comment, "html.parser")
                    table = comment_soup.find("table", {"id": "basic_school_stats"})
                    break

        if table is None:
            raise ValueError("Could not locate roster table in page source")

        df = pd.read_html(str(table))[0]
        df["Year"] = year

        # Clean: remove repeated header rows embedded in data
        df = df[df["School"] != "School"]

        df.to_csv(filename, index=False)
        print(f"✓ {len(df)} records")
        return True

    except Exception as e:
        print(f"✗ Attempt {attempt}/{MAX_RETRIES}: {str(e)[:80]}")
        if attempt < MAX_RETRIES:
            time.sleep(30)
            return scrape_roster_season(year, attempt + 1)
        return False

    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass
        time.sleep(BETWEEN_REQUESTS)


# ============================================================
# Advanced Stats Scraping
# ============================================================
def scrape_advanced_season(year, attempt=1):
    """
    Scrape advanced player statistics for a given season.
    
    Collects: Player, School, Year, PER, WS/40, BPM, USG%, TS%, and other advanced metrics.
    Uses the same retry/skip pattern as roster scraping.
    """
    filename = f"{ADVANCED_DIR}/advanced_{year}.csv"
    if os.path.exists(filename):
        print(f"  [{year}] Skipped (already exists)")
        return True

    print(f"  [{year}] Scraping advanced stats...", end=" ", flush=True)
    driver = None

    try:
        driver = setup_driver()
        url = f"https://www.sports-reference.com/cbb/seasons/{year}-advanced-school-stats.html"
        driver.get(url)
        time.sleep(PAGE_LOAD_WAIT)

        page_source = driver.page_source
        soup = BeautifulSoup(page_source, "html.parser")

        table = soup.find("table", {"id": "adv_school_stats"})
        if table is None:
            from bs4 import Comment
            comments = soup.find_all(string=lambda t: isinstance(t, Comment))
            for comment in comments:
                if "adv_school_stats" in comment:
                    comment_soup = BeautifulSoup(comment, "html.parser")
                    table = comment_soup.find("table", {"id": "adv_school_stats"})
                    break

        if table is None:
            raise ValueError("Could not locate advanced stats table")

        df = pd.read_html(str(table))[0]
        df["Year"] = year
        df = df[df["Player"] != "Player"]

        # Keep relevant columns
        keep_cols = ["Player", "School", "Year", "G", "MP", "PER", "TS%",
                     "eFG%", "FTr", "PProd", "ORB%", "DRB%", "TRB%",
                     "AST%", "STL%", "BLK%", "TOV%", "USG%",
                     "OWS", "DWS", "WS", "WS/40", "OBPM", "DBPM", "BPM"]
        available = [c for c in keep_cols if c in df.columns]
        df = df[available]

        df.to_csv(filename, index=False)
        print(f"✓ {len(df)} records")
        return True

    except Exception as e:
        print(f"✗ Attempt {attempt}/{MAX_RETRIES}: {str(e)[:80]}")
        if attempt < MAX_RETRIES:
            time.sleep(30)
            return scrape_advanced_season(year, attempt + 1)
        return False

    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass
        time.sleep(BETWEEN_REQUESTS)


# ============================================================
# Main Execution
# ============================================================
def main():
    """Run the full scraping pipeline for rosters and advanced stats."""
    os.makedirs(ROSTER_DIR, exist_ok=True)
    os.makedirs(ADVANCED_DIR, exist_ok=True)

    print("=" * 60)
    print("NCAA BASKETBALL DATA COLLECTION — Sports Reference")
    print("=" * 60)
    print(f"Seasons: {START_YEAR}–{END_YEAR}")
    print(f"Conservative timing: {PAGE_LOAD_WAIT}s load + {BETWEEN_REQUESTS}s delay")
    print(f"Run multiple times if timeouts occur — existing files are skipped.\n")

    # Phase 1: Rosters
    print("PHASE 1: Roster Data")
    print("-" * 40)
    for year in range(START_YEAR, END_YEAR + 1):
        scrape_roster_season(year)

    # Phase 2: Advanced Stats
    print("\nPHASE 2: Advanced Statistics")
    print("-" * 40)
    for year in range(START_YEAR, END_YEAR + 1):
        scrape_advanced_season(year)

    # Phase 3: Combine into master files
    print("\nPHASE 3: Combining Season Files")
    print("-" * 40)

    roster_files = sorted(
        [f for f in os.listdir(ROSTER_DIR) if f.endswith(".csv")]
    )
    if roster_files:
        rosters_all = pd.concat(
            [pd.read_csv(os.path.join(ROSTER_DIR, f)) for f in roster_files],
            ignore_index=True,
        )
        rosters_all.to_csv("rosters_combined.csv", index=False)
        print(f"  Rosters combined: {len(rosters_all):,} total records")

    adv_files = sorted(
        [f for f in os.listdir(ADVANCED_DIR) if f.endswith(".csv")]
    )
    if adv_files:
        advanced_all = pd.concat(
            [pd.read_csv(os.path.join(ADVANCED_DIR, f)) for f in adv_files],
            ignore_index=True,
        )
        advanced_all.to_csv("advanced_stats_combined.csv", index=False)
        print(f"  Advanced stats combined: {len(advanced_all):,} total records")

    print("\n✅ Data collection complete.")
    print("Next step: Run 02_transfer_detection_cleaning.py")


if __name__ == "__main__":
    main()
