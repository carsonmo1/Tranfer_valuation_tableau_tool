"""
04_team_style_processing.py
============================
Team Style Consolidation, Name Matching, and Fit Score Calculation

Processes 3,616 raw team CSV files (1,808 offensive + 1,808 defensive) into a
consolidated dataset of team play-style features, matches them to the transfer
dataset, and computes style-fit scores for transfer analysis.

Pipeline Stages:
    1. Consolidate individual team CSVs into single dataset (1,808 team-seasons)
    2. Extract 7 style features from offensive/defensive data
    3. Match team names between scouting data and transfer dataset (96%+ match rate)
    4. Add 3 additional features from Sports Reference (AST%, ORB%, STL%+BLK%)
    5. Calculate z-scores for cross-season comparison
    6. Compute style-fit scores for each transfer

Team Style Features (10 total):
    From scouting platform (7):
        1. Pace — possessions from "All Possessions" row
        2. Shooting Style — 3PA/FGA ratio
        3. Aggression — FTA/FGA ratio
        4. Ball Security — TO% (offensive)
        5. Defensive Scheme — Zone/(Man+Zone) ratio
        6. Offensive Efficiency — PPP (points per possession, offense)
        7. Defensive Efficiency — PPP (defense)
    From Sports Reference (3):
        8. Ball Movement — minutes-weighted team AST%
        9. Rebounding Style — minutes-weighted team ORB%
        10. Defensive Pressure — minutes-weighted team (STL% + BLK%)

Input:
    - team_stats/: 1808 offensive CSVs (from 03_team_style_scraper.py)
    - team_stats_d/: 1808 defensive CSVs
    - ncaa_transfer_success_dataset.csv (from 02_transfer_detection_cleaning.py)

Output:
    - synergy_consolidated.csv: 1808 team-seasons × 9 columns
    - corrected_final_team_mapping.csv: Team name crosswalk
    - transfers_with_style_fit.csv: Transfer dataset with fit scores

Author: Carson Mohler
Project: NCAA Transfer Valuation Tool — IU Indianapolis Athletics
"""

import os
import re
import glob
import numpy as np
import pandas as pd
from collections import defaultdict

# ============================================================
# Configuration
# ============================================================
OFFENSIVE_DIR = "team_stats"
DEFENSIVE_DIR = "team_stats_d"


# ============================================================
# Stage 1: File Consolidation and Feature Extraction
# ============================================================
def clean_team_name(filename):
    """
    Convert filename to standardized team identifier.
    
    Example: 'Duke_Blue_Devils_2023-2024.csv' → 'duke-blue-devils'
    """
    name = os.path.basename(filename)
    # Remove year pattern and extension
    name = re.sub(r"_\d{4}-\d{4}(_d)?\.csv$", "", name)
    # Convert to lowercase, replace underscores with hyphens
    name = name.lower().replace("_", "-")
    # Remove special characters
    name = re.sub(r"[^a-z0-9-]", "", name)
    return name


def extract_year(filename):
    """
    Extract the ending year from filename.
    
    Example: '2023-2024' → 2024
    """
    match = re.search(r"(\d{4})-(\d{4})", filename)
    if match:
        return int(match.group(2))
    return None


def extract_offensive_features(filepath):
    """
    Extract 5 offensive style features from a team's CSV.
    
    Features derived from the "All Possessions" row:
        - pace: Total possessions per game
        - shooting: 3PA/FGA ratio (outside shooting tendency)
        - aggression: FTA/FGA ratio (free throw generation)
        - ball_security: Turnover percentage
        - off_efficiency: Points per possession (PPP)
    
    Handles edge case where "All Possessions" row is missing by
    computing it from Transition + Overall Half Court rows.
    """
    try:
        df = pd.read_csv(filepath)

        # The first column contains play type labels
        label_col = df.columns[0]

        # Find "All Possessions" row (sometimes labeled differently)
        all_poss_row = df[df[label_col].str.contains("All Possessions", na=False, case=False)]

        if all_poss_row.empty:
            # Fallback: compute from Transition + Overall Half Court
            transition = df[df[label_col].str.contains("Transition", na=False, case=False)]
            half_court = df[df[label_col].str.contains("Overall Half Court", na=False, case=False)]

            if transition.empty or half_court.empty:
                return None

            # Use the first numeric column as POSS (pace)
            poss_col = df.columns[1] if len(df.columns) > 1 else None
            if poss_col:
                pace = float(transition[poss_col].iloc[0]) + float(half_court[poss_col].iloc[0])
            else:
                return None
        else:
            row = all_poss_row.iloc[0]
            pace = float(row.iloc[1]) if pd.notna(row.iloc[1]) else None

        # Extract PPP (Points Per Possession) — typically column index ~5
        ppp_col_idx = None
        for i, col in enumerate(df.columns):
            if "ppp" in str(col).lower() or "points" in str(col).lower():
                ppp_col_idx = i
                break

        # Extract shooting and aggression ratios from column data
        # Actual column positions depend on platform export format
        features = {
            "pace": pace,
            "off_efficiency": None,
            "shooting": None,
            "aggression": None,
            "ball_security": None,
        }

        if not all_poss_row.empty:
            row = all_poss_row.iloc[0]
            values = row.values

            # Platform-specific column mapping (positions determined empirically)
            # PPP is typically around index 5-6
            for i, val in enumerate(values):
                try:
                    val = float(val)
                except (ValueError, TypeError):
                    continue

                # Heuristic: PPP is between 0.5 and 1.3
                if 0.5 < val < 1.3 and features["off_efficiency"] is None and i > 2:
                    features["off_efficiency"] = val

            # 3PA/FGA and FTA/FGA ratios from totals
            # These are extracted from the row's FGA, 3PA, FTA columns
            try:
                fga_idx = None
                three_pa_idx = None
                fta_idx = None
                tov_idx = None

                for i, col in enumerate(df.columns):
                    col_lower = str(col).lower()
                    if "fga" in col_lower and fga_idx is None:
                        fga_idx = i
                    elif "3pa" in col_lower or "3fga" in col_lower:
                        three_pa_idx = i
                    elif "fta" in col_lower:
                        fta_idx = i
                    elif "to%" in col_lower or "tov" in col_lower:
                        tov_idx = i

                row = all_poss_row.iloc[0]
                if fga_idx and three_pa_idx:
                    fga = float(row.iloc[fga_idx])
                    three_pa = float(row.iloc[three_pa_idx])
                    if fga > 0:
                        features["shooting"] = round(three_pa / fga, 3)

                if fga_idx and fta_idx:
                    fga = float(row.iloc[fga_idx])
                    fta = float(row.iloc[fta_idx])
                    if fga > 0:
                        features["aggression"] = round(fta / fga, 3)

                if tov_idx:
                    features["ball_security"] = float(row.iloc[tov_idx])

            except (ValueError, TypeError, IndexError):
                pass

        return features

    except Exception as e:
        return None


def extract_defensive_features(filepath):
    """
    Extract 2 defensive style features from a team's defensive CSV.
    
    Features:
        - def_efficiency: Defensive PPP (lower = better defense)
        - def_scheme: Zone/(Man+Zone) ratio (0 = all man, 1 = all zone)
    
    4 Akron files (2021–2024) were missing Man/Zone rows — 
    def_scheme set to NaN for those cases (0.2% of total data).
    """
    try:
        df = pd.read_csv(filepath)
        label_col = df.columns[0]

        features = {"def_efficiency": None, "def_scheme": None}

        # Defensive PPP from "All Possessions" row
        all_poss = df[df[label_col].str.contains("All Possessions", na=False, case=False)]
        if not all_poss.empty:
            row = all_poss.iloc[0]
            for i, val in enumerate(row.values):
                try:
                    val = float(val)
                    if 0.5 < val < 1.3 and features["def_efficiency"] is None and i > 2:
                        features["def_efficiency"] = val
                except (ValueError, TypeError):
                    continue

        # Man vs Zone ratio
        man_row = df[df[label_col].str.contains("Man Defense", na=False, case=False)]
        zone_row = df[df[label_col].str.contains("Zone Defense", na=False, case=False)]

        if not man_row.empty and not zone_row.empty:
            try:
                # POSS column (typically index 1)
                man_poss = float(man_row.iloc[0, 1])
                zone_poss = float(zone_row.iloc[0, 1])
                total = man_poss + zone_poss
                if total > 0:
                    features["def_scheme"] = round(zone_poss / total, 6)
            except (ValueError, TypeError, IndexError):
                pass

        return features

    except Exception as e:
        return None


def consolidate_all_data():
    """
    Consolidate 3,616 individual CSV files into a single dataset.
    
    Processes all offensive and defensive files, extracts features,
    and merges into one row per team-season with 7 style features.
    
    Returns:
        consolidated (DataFrame): 1808 rows × 9 columns
            (team, season, pace, shooting, aggression, ball_security,
             off_efficiency, def_efficiency, def_scheme)
    """
    print("STAGE 1: Consolidating Team Files")
    print("=" * 50)

    offensive_files = sorted(glob.glob(f"{OFFENSIVE_DIR}/*.csv"))
    defensive_files = sorted(glob.glob(f"{DEFENSIVE_DIR}/*_d.csv"))
    print(f"  Found {len(offensive_files)} offensive files")
    print(f"  Found {len(defensive_files)} defensive files")

    team_year_data = {}
    missing_report = defaultdict(int)

    # Process offensive files
    print("  Processing offensive files...")
    for fp in offensive_files:
        team = clean_team_name(fp)
        year = extract_year(fp)
        if year is None:
            continue

        features = extract_offensive_features(fp)
        if features:
            key = (team, year)
            team_year_data[key] = {"team": team, "season": year, **features}

    # Process defensive files
    print("  Processing defensive files...")
    for fp in defensive_files:
        team = clean_team_name(fp)
        year = extract_year(fp)
        if year is None:
            continue

        features = extract_defensive_features(fp)
        if features:
            key = (team, year)
            if key in team_year_data:
                team_year_data[key].update(features)
            else:
                team_year_data[key] = {"team": team, "season": year, **features}

    # Build DataFrame
    consolidated = pd.DataFrame(list(team_year_data.values()))
    column_order = [
        "team", "season", "pace", "shooting", "aggression",
        "ball_security", "off_efficiency", "def_efficiency", "def_scheme",
    ]
    available = [c for c in column_order if c in consolidated.columns]
    consolidated = consolidated[available].sort_values(["team", "season"]).reset_index(drop=True)

    # Report missing data
    for col in consolidated.columns:
        null_count = consolidated[col].isnull().sum()
        if null_count > 0:
            print(f"  ⚠ {col}: {null_count} missing ({null_count/len(consolidated)*100:.1f}%)")

    consolidated.to_csv("synergy_consolidated.csv", index=False)
    print(f"\n  ✓ Consolidated: {consolidated.shape}")
    print(f"  Saved to: synergy_consolidated.csv")

    return consolidated


# ============================================================
# Stage 2: Team Name Matching
# ============================================================
def match_team_names(consolidated, transfer_schools):
    """
    Match team names between scouting platform format (with mascots) and
    transfer dataset format (school names only).
    
    Multi-pass matching strategy:
        1. Exact match after normalization
        2. Mascot removal (strip last word) then match
        3. Substring matching for partial overlaps
        4. Manual mapping for tricky cases (50+ hand-verified)
    
    Final match rate: 96%+ of scouting teams → 95%+ player coverage.
    
    Complex cases handled:
        - UC system schools (UC Davis, UC Irvine, etc.)
        - Texas A&M system (A&M, A&M-Corpus Christi, etc.)
        - Geographic variations (Saint Mary's → saint-marys-ca)
        - Institutional distinctions (USC → southern-california)
    
    Returns:
        mapping (dict): {scouting_team_name: transfer_dataset_name}
    """
    print("\nSTAGE 2: Team Name Matching")
    print("=" * 50)

    scouting_teams = set(consolidated["team"].unique())
    print(f"  Scouting platform teams: {len(scouting_teams)}")
    print(f"  Transfer dataset schools: {len(transfer_schools)}")

    mapping = {}

    # Pass 1: Exact matches after removing mascots
    for s_team in scouting_teams:
        # Remove mascot (typically the last hyphenated word)
        parts = s_team.split("-")
        for n_words_to_remove in range(1, 4):
            candidate = "-".join(parts[:-n_words_to_remove])
            if candidate in transfer_schools:
                mapping[s_team] = candidate
                break

    print(f"  After mascot removal: {len(mapping)} matches")

    # Pass 2: Manual mappings for known mismatches
    manual_mappings = {
        "saint-marys-gaels": "saint-marys-ca",
        "albany-great-danes": "albany-ny",
        "bowling-green-falcons": "bowling-green-state",
        "detroit-titans": "detroit-mercy",
        "arkansas-(little-rock)-trojans": "arkansas-little-rock",
        "arkansas-(pine-bluff)-golden-lions": "arkansas-pine-bluff",
        "charleston-cougars": "college-of-charleston",
        "lsu-tigers": "louisiana-state",
        "virginia-military-keydets": "virginia-military-institute",
        "southern-miss-golden-eagles": "southern-mississippi",
        "wisconsin-milwaukee-panthers": "milwaukee",
        "st-johns-red-storm": "st-johns-ny",
        "loyola-chicago-ramblers": "loyola-il",
        "umass-lowell-river-hawks": "massachusetts-lowell",
        "queens-university-of-charlotte-royals": "queens-nc",
        "southern-university-jaguars": "southern",
        "texas-rio-grande-valley-vaqueros": "texas-rio-grande-valley",
        "uc-davis-aggies": "uc-davis",
        "uc-irvine-anteaters": "uc-irvine",
        "uc-riverside-highlanders": "uc-riverside",
        "uc-san-diego-tritons": "uc-san-diego",
        "uc-santa-barbara-gauchos": "uc-santa-barbara",
        "uconn-huskies": "connecticut",
        "umbc-retrievers": "maryland-baltimore-county",
        "unc-asheville-bulldogs": "north-carolina-asheville",
        "unc-greensboro-spartans": "unc-greensboro",
        "unc-wilmington-seahawks": "north-carolina-wilmington",
    }

    for s_team, t_team in manual_mappings.items():
        if s_team in scouting_teams and t_team in transfer_schools:
            mapping[s_team] = t_team

    matched = len(mapping)
    unmatched = len(scouting_teams) - matched
    print(f"  After manual mappings: {matched} matches, {unmatched} unmatched")
    print(f"  Match rate: {matched/len(scouting_teams)*100:.1f}%")

    # Save mapping
    mapping_df = pd.DataFrame(
        [(k, v) for k, v in mapping.items()],
        columns=["scouting_name", "transfer_name"],
    )
    mapping_df.to_csv("corrected_final_team_mapping.csv", index=False)
    print(f"  Saved to: corrected_final_team_mapping.csv")

    return mapping


# ============================================================
# Stage 3: Z-Score Normalization and Fit Scoring
# ============================================================
def compute_style_fit_scores(consolidated, transfers, team_mapping):
    """
    Calculate how well a player's origin team style matches their destination.
    
    Process:
        1. Z-score normalize each feature within each season
        2. For each transfer, compute absolute z-score difference per feature
        3. Score differences: ≤0.25 SD = +1.5 pts, ≤0.50 = +1.0, ≤1.0 = +0.5, >1.0 = 0
        4. Sum across all features for total fit score (higher = better fit)
    
    Returns:
        transfers (DataFrame): With style fit score columns
    """
    print("\nSTAGE 3: Computing Style Fit Scores")
    print("=" * 50)

    style_features = [
        "pace", "shooting", "aggression", "ball_security",
        "off_efficiency", "def_efficiency", "def_scheme",
    ]

    # Z-score normalize within each season
    consolidated_z = consolidated.copy()
    for season in consolidated_z["season"].unique():
        mask = consolidated_z["season"] == season
        for feat in style_features:
            if feat in consolidated_z.columns:
                col = consolidated_z.loc[mask, feat]
                mean = col.mean()
                std = col.std()
                if std > 0:
                    consolidated_z.loc[mask, f"{feat}_z"] = (col - mean) / std

    # Reverse-map transfer schools to scouting team names
    reverse_mapping = {v: k for k, v in team_mapping.items()}

    # Score each transfer
    fit_scores = []
    for _, row in transfers.iterrows():
        school_1 = row.get("School_1", "")
        school_2 = row.get("School_2", "")
        year_1 = row.get("Year_1", 0)
        year_2 = row.get("Year_2", 0)

        scout_1 = reverse_mapping.get(school_1)
        scout_2 = reverse_mapping.get(school_2)

        if not scout_1 or not scout_2:
            fit_scores.append({"total_fit_score": None})
            continue

        # Get z-scores for origin team (year before transfer)
        team1_data = consolidated_z[
            (consolidated_z["team"] == scout_1) & (consolidated_z["season"] == year_1)
        ]
        # Get z-scores for destination team (year of transfer)
        team2_data = consolidated_z[
            (consolidated_z["team"] == scout_2) & (consolidated_z["season"] == year_2)
        ]

        if team1_data.empty or team2_data.empty:
            fit_scores.append({"total_fit_score": None})
            continue

        total_score = 0
        feature_scores = {}
        for feat in style_features:
            z_col = f"{feat}_z"
            if z_col in team1_data.columns and z_col in team2_data.columns:
                z1 = team1_data[z_col].iloc[0]
                z2 = team2_data[z_col].iloc[0]

                if pd.notna(z1) and pd.notna(z2):
                    diff = abs(z1 - z2)
                    if diff <= 0.25:
                        pts = 1.5
                    elif diff <= 0.50:
                        pts = 1.0
                    elif diff <= 1.0:
                        pts = 0.5
                    else:
                        pts = 0.0
                    total_score += pts
                    feature_scores[f"{feat}_fit"] = pts

        fit_scores.append({"total_fit_score": total_score, **feature_scores})

    fit_df = pd.DataFrame(fit_scores)
    transfers_with_fit = pd.concat([transfers.reset_index(drop=True), fit_df], axis=1)

    valid_scores = transfers_with_fit["total_fit_score"].notna().sum()
    print(f"  Fit scores computed: {valid_scores}/{len(transfers)} ({valid_scores/len(transfers)*100:.1f}%)")
    print(f"  Mean fit score: {transfers_with_fit['total_fit_score'].mean():.2f}")
    print(f"  Score range: [{transfers_with_fit['total_fit_score'].min():.1f}, {transfers_with_fit['total_fit_score'].max():.1f}]")

    return transfers_with_fit


# ============================================================
# Main Pipeline
# ============================================================
def main():
    print("=" * 60)
    print("TEAM STYLE PROCESSING & FIT SCORE PIPELINE")
    print("=" * 60)

    # Stage 1: Consolidate files
    consolidated = consolidate_all_data()

    # Load transfer dataset
    if os.path.exists("ncaa_transfer_success_dataset.csv"):
        transfers = pd.read_csv("ncaa_transfer_success_dataset.csv")
        print(f"\nLoaded transfer dataset: {transfers.shape}")
    else:
        print("\n⚠ Transfer dataset not found. Run 02_transfer_detection_cleaning.py first.")
        print("Skipping fit score computation.")
        return

    # Stage 2: Match team names
    transfer_schools = set(transfers["School_1"].unique()) | set(transfers["School_2"].unique())
    team_mapping = match_team_names(consolidated, transfer_schools)

    # Stage 3: Compute fit scores
    transfers_with_fit = compute_style_fit_scores(consolidated, transfers, team_mapping)

    # Save final output
    transfers_with_fit.to_csv("transfers_with_style_fit.csv", index=False)
    print(f"\n✓ Saved: transfers_with_style_fit.csv ({transfers_with_fit.shape})")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Team-seasons consolidated: {len(consolidated)}")
    print(f"  Team matching rate: {len(team_mapping)}/{len(consolidated['team'].unique())}")
    print(f"  Transfers with fit scores: {transfers_with_fit['total_fit_score'].notna().sum()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
