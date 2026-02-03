"""
03_team_style_scraper.py
========================
NCAA Team Offensive & Defensive Style Data Collection

Selenium-based scraper for collecting team-level play style statistics from a
subscription-based scouting platform. Collects per-possession offensive and
defensive data for all D1 teams across 5 seasons (2021–2025).

Data collected per team-season (offensive + defensive):
    - Play type distributions (transition, half court, etc.)
    - Possession counts, PPP (points per possession)
    - Shooting splits (FGA, FGM, 3PA, FTA, FT%)
    - Turnover rates, scoring frequency
    - Defensive scheme usage (man vs zone ratios)

Requires:
    - Active subscription and manual login (credentials not stored in code)
    - Chrome WebDriver (selenium)
    - Stable internet connection (~3600 page loads over full run)

Output:
    - team_stats/: 1808 offensive CSV files (one per team-season)
    - team_stats_d/: 1808 defensive CSV files with '_d' suffix
    - team_links_backup.pkl: Cached team URLs for resumability

Technical Notes:
    - Manual login required at start (platform uses SSO authentication)
    - Team links extracted via infinite-scroll pagination (~364 D1 teams)
    - Each team page requires: year dropdown selection → stat toggle → table scrape
    - Random delays (1-3s) between actions to maintain session stability
    - Built-in skip logic for already-scraped files (safe to re-run after timeouts)
    - 8 Akron defensive files had missing Man/Zone rows — patched with
      Transition + Overall Half Court = All Possessions calculation

Author: Carson Mohler
Project: NCAA Transfer Valuation Tool — IU Indianapolis Athletics
"""

import os
import re
import time
import random
import pickle
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    StaleElementReferenceException,
    TimeoutException,
    NoSuchElementException,
)

# ============================================================
# Configuration
# ============================================================
OFFENSIVE_DIR = "team_stats"
DEFENSIVE_DIR = "team_stats_d"
TEAM_LINKS_BACKUP = "team_links_backup.pkl"

LOGIN_URL = (
    "https://auth.synergysportstech.com/Account/Login?"
    "ReturnUrl=%2Fconnect%2Fauthorize%2Fcallback%3F"
    "client_id%3Dclient.basketball.teamsite%26"
    "redirect_uri%3Dhttps%253A%252F%252Fapps.synergysports.com%252Fbasketball%252Flogin%26"
    "response_type%3Dcode%26scope%3Dopenid%2520offline_access%2520api.config%2520"
    "api.security%2520api.basketball%2520api.sport%2520api.editor%26"
    "state%3Dc0fcffdd665540f9a3103a95ae6933b6%26"
    "code_challenge%3D_Fn4TXaCm0eV7L8smIj_rayt2haqEy7oBxamBGPfT2E%26"
    "code_challenge_method%3DS256"
)

YEAR_OPTIONS = [
    "2024-2025",
    "2023-2024",
    "2022-2023",
    "2021-2022",
    "2020-2021",
]


def clean_filename(name):
    """Sanitize team name for filesystem-safe filename."""
    return re.sub(r"[^\w\s-]", "", name).replace(" ", "_")


# ============================================================
# Team Link Extraction
# ============================================================
def get_all_team_links(driver, wait):
    """
    Extract all D1 team links via infinite-scroll pagination.
    
    The platform loads teams in batches as the user scrolls. This function
    scrolls the team list container repeatedly until no new teams appear,
    then extracts all team name/URL pairs.
    
    Returns:
        team_links (list): List of (team_name, team_url) tuples (~364 teams)
    """
    print("Extracting team links via scroll pagination...")

    # Navigate to TEAM tab and select NCAA Division I
    wait.until(EC.element_to_be_clickable((By.LINK_TEXT, "TEAM"))).click()
    time.sleep(2)

    team_links = []
    last_count = 0
    scroll_attempts = 0
    max_scroll_attempts = 50

    while scroll_attempts < max_scroll_attempts:
        # Find team elements currently loaded
        team_elements = driver.find_elements(
            By.CSS_SELECTOR, "a[data-testid='team-link']"
        )

        current_count = len(team_elements)
        if current_count == last_count:
            scroll_attempts += 1
            if scroll_attempts >= 5:
                break
        else:
            scroll_attempts = 0
            last_count = current_count

        # Scroll the container to trigger loading more teams
        if team_elements:
            driver.execute_script(
                "arguments[0].scrollIntoView(true);", team_elements[-1]
            )
        time.sleep(1.5 + random.random())

    # Extract name and URL from all loaded team elements
    team_elements = driver.find_elements(
        By.CSS_SELECTOR, "a[data-testid='team-link']"
    )
    for elem in team_elements:
        try:
            name = elem.text.strip()
            url = elem.get_attribute("href")
            if name and url:
                team_links.append((name, url))
        except StaleElementReferenceException:
            continue

    # Deduplicate
    team_links = list(dict.fromkeys(team_links))
    print(f"  Found {len(team_links)} unique teams")

    # Save backup for resumability
    with open(TEAM_LINKS_BACKUP, "wb") as f:
        pickle.dump(team_links, f)
    print(f"  Saved to {TEAM_LINKS_BACKUP}")

    return team_links


# ============================================================
# Table Scraping
# ============================================================
def scrape_team_table_robust(driver, wait, team_name, year_text):
    """
    Robustly scrape a team's stats table with multiple fallback strategies.
    
    Tries: (1) direct table element, (2) JavaScript innerHTML extraction,
    (3) full page source parsing. Handles stale element errors from
    dynamic content loading.
    
    Returns:
        df (DataFrame): Scraped table data, or empty DataFrame on failure
    """
    try:
        # Try direct table scraping
        time.sleep(2 + random.random())
        table = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "table"))
        )
        table_html = table.get_attribute("outerHTML")
        df = pd.read_html(table_html)[0]
        return df

    except StaleElementReferenceException:
        # Retry after brief wait
        time.sleep(3)
        try:
            table = driver.find_element(By.CSS_SELECTOR, "table")
            table_html = driver.execute_script(
                "return arguments[0].outerHTML;", table
            )
            df = pd.read_html(table_html)[0]
            return df
        except Exception:
            pass

    except (TimeoutException, NoSuchElementException):
        pass

    except Exception as e:
        print(f"    ⚠ Unexpected error scraping {team_name} {year_text}: {str(e)[:60]}")

    return pd.DataFrame()


# ============================================================
# Offensive Stats Processing
# ============================================================
def process_team_data_offense(driver, wait, team_links, max_tables=2000):
    """
    Scrape offensive statistics for all teams across all seasons.
    
    For each team: navigates to team page → clicks Possessions/Game toggle →
    iterates through year dropdown → scrapes table → saves CSV.
    
    Skips files that already exist (safe to re-run after failures).
    
    Returns:
        table_count (int): Number of tables successfully scraped
        successful_teams (int): Teams with at least one season scraped
        failed_teams (list): Teams that failed completely
    """
    os.makedirs(OFFENSIVE_DIR, exist_ok=True)
    table_count = 0
    successful_teams = 0
    failed_teams = []

    for idx, (team_name, team_url) in enumerate(team_links):
        print(f"\n[{idx+1}/{len(team_links)}] {team_name}")
        team_success = False

        try:
            driver.get(team_url)
            time.sleep(3 + random.random())

            # Click "Possessions/Game" toggle for per-possession stats
            try:
                poss_toggle = wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, "//span[contains(text(), 'Possessions')]")
                    )
                )
                driver.execute_script("arguments[0].click();", poss_toggle)
                time.sleep(1.5)
            except Exception:
                print("  ⚠ Could not find Possessions toggle")

            # Iterate through seasons
            for year_text in YEAR_OPTIONS:
                safe_name = clean_filename(team_name)
                filename = f"{OFFENSIVE_DIR}/{safe_name}_{year_text}.csv".replace(" ", "_")

                if os.path.exists(filename):
                    print(f"  {year_text}: skipped (exists)")
                    table_count += 1
                    team_success = True
                    continue

                try:
                    # Open year dropdown
                    season_arrow = driver.find_element(
                        By.CSS_SELECTOR, "[data-testid='season-selector'] .arrow"
                    )
                    driver.execute_script("arguments[0].click();", season_arrow)
                    time.sleep(1.5 + random.random())

                    # Select year
                    option = wait.until(
                        EC.element_to_be_clickable(
                            (By.XPATH, f"//div[@role='option']//span[text()='{year_text}']")
                        )
                    )
                    driver.execute_script("arguments[0].click();", option)
                    time.sleep(2 + random.random())

                    # Scrape table
                    df = scrape_team_table_robust(driver, wait, team_name, year_text)

                    if not df.empty:
                        df.to_csv(filename, index=False)
                        print(f"  {year_text}: ✓ ({len(df)} rows)")
                        table_count += 1
                        team_success = True
                    else:
                        print(f"  {year_text}: ✗ empty table")

                except Exception as e:
                    print(f"  {year_text}: ✗ {str(e)[:50]}")

                if table_count >= max_tables:
                    print(f"\nReached {max_tables} table limit.")
                    return table_count, successful_teams, failed_teams

        except Exception as e:
            print(f"  Team-level error: {str(e)[:60]}")

        if team_success:
            successful_teams += 1
        else:
            failed_teams.append(team_name)

    return table_count, successful_teams, failed_teams


# ============================================================
# Defensive Stats Processing
# ============================================================
def process_team_data_defense(driver, wait, team_links, max_tables=2000):
    """
    Scrape defensive statistics for all teams across all seasons.
    
    Same workflow as offensive scraping, with an additional step to click
    the "Defense" toggle after the Possessions/Game toggle.
    
    Files saved to team_stats_d/ with '_d' suffix.
    """
    os.makedirs(DEFENSIVE_DIR, exist_ok=True)
    table_count = 0
    successful_teams = 0
    failed_teams = []

    for idx, (team_name, team_url) in enumerate(team_links):
        print(f"\n[{idx+1}/{len(team_links)}] {team_name} (defense)")
        team_success = False

        try:
            driver.get(team_url)
            time.sleep(3 + random.random())

            # Click Possessions/Game toggle
            try:
                poss_toggle = wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, "//span[contains(text(), 'Possessions')]")
                    )
                )
                driver.execute_script("arguments[0].click();", poss_toggle)
                time.sleep(1.5)
            except Exception:
                pass

            # Click Defense toggle
            try:
                def_toggle = wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, "//span[contains(text(), 'Defense')]")
                    )
                )
                driver.execute_script("arguments[0].click();", def_toggle)
                time.sleep(1.5)
            except Exception:
                print("  ⚠ Could not find Defense toggle")

            for year_text in YEAR_OPTIONS:
                safe_name = clean_filename(team_name)
                filename = f"{DEFENSIVE_DIR}/{safe_name}_{year_text}_d.csv".replace(" ", "_")

                if os.path.exists(filename):
                    print(f"  {year_text}: skipped (exists)")
                    table_count += 1
                    team_success = True
                    continue

                try:
                    season_arrow = driver.find_element(
                        By.CSS_SELECTOR, "[data-testid='season-selector'] .arrow"
                    )
                    driver.execute_script("arguments[0].click();", season_arrow)
                    time.sleep(1.5 + random.random())

                    option = wait.until(
                        EC.element_to_be_clickable(
                            (By.XPATH, f"//div[@role='option']//span[text()='{year_text}']")
                        )
                    )
                    driver.execute_script("arguments[0].click();", option)
                    time.sleep(2 + random.random())

                    df = scrape_team_table_robust(driver, wait, team_name, year_text)

                    if not df.empty:
                        df.to_csv(filename, index=False)
                        print(f"  {year_text}: ✓ ({len(df)} rows)")
                        table_count += 1
                        team_success = True
                    else:
                        print(f"  {year_text}: ✗ empty table")

                except Exception as e:
                    print(f"  {year_text}: ✗ {str(e)[:50]}")

                if table_count >= max_tables:
                    return table_count, successful_teams, failed_teams

        except Exception as e:
            print(f"  Team-level error: {str(e)[:60]}")

        if team_success:
            successful_teams += 1
        else:
            failed_teams.append(team_name)

    return table_count, successful_teams, failed_teams


# ============================================================
# Main Execution
# ============================================================
def main():
    print("=" * 60)
    print("TEAM STYLE DATA COLLECTION — Offensive & Defensive Stats")
    print("=" * 60)
    print(f"Seasons: {YEAR_OPTIONS}")
    print(f"Output: {OFFENSIVE_DIR}/ and {DEFENSIVE_DIR}/\n")

    driver = webdriver.Chrome()
    wait = WebDriverWait(driver, 20)

    try:
        # Step 1: Login (manual — SSO authentication)
        driver.get(LOGIN_URL)
        input("Login manually in the browser, then press Enter here...")

        # Step 2: Get team links (or load from backup)
        if os.path.exists(TEAM_LINKS_BACKUP):
            load_existing = input(f"Found {TEAM_LINKS_BACKUP}. Load existing? (y/n): ").lower()
            if load_existing == "y":
                with open(TEAM_LINKS_BACKUP, "rb") as f:
                    team_links = pickle.load(f)
                print(f"Loaded {len(team_links)} teams from backup.")
            else:
                team_links = get_all_team_links(driver, wait)
        else:
            team_links = get_all_team_links(driver, wait)

        # Step 3: Scrape offensive stats
        print("\n" + "=" * 60)
        print("PHASE 1: OFFENSIVE STATS")
        print("=" * 60)
        off_count, off_success, off_failed = process_team_data_offense(
            driver, wait, team_links
        )
        print(f"\nOffensive scraping complete: {off_count} tables from {off_success} teams")
        if off_failed:
            print(f"Failed teams: {off_failed[:10]}...")

        # Step 4: Scrape defensive stats
        print("\n" + "=" * 60)
        print("PHASE 2: DEFENSIVE STATS")
        print("=" * 60)
        def_count, def_success, def_failed = process_team_data_defense(
            driver, wait, team_links
        )
        print(f"\nDefensive scraping complete: {def_count} tables from {def_success} teams")
        if def_failed:
            print(f"Failed teams: {def_failed[:10]}...")

    finally:
        driver.quit()

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE")
    print(f"  Offensive files: {len(os.listdir(OFFENSIVE_DIR)) if os.path.exists(OFFENSIVE_DIR) else 0}")
    print(f"  Defensive files: {len(os.listdir(DEFENSIVE_DIR)) if os.path.exists(DEFENSIVE_DIR) else 0}")
    print("  Next step: Run 04_team_style_processing.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
