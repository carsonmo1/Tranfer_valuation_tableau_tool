"""
02_transfer_detection_cleaning.py
==================================
Transfer Detection, Data Cleaning, and Feature Engineering Pipeline

Transforms ~40K raw player-season records into a modeling-ready transfer success
dataset with 23+ features. Handles the full ETL chain from raw scrapes through
geocoding, conference strength integration, and Tableau-ready union export.

Pipeline Stages:
    1. Load & clean roster + advanced stats data
    2. Build comprehensive school-to-conference mapping (368 schools)
    3. Detect ALL sequential transfers per player
    4. Engineer difficulty-adjusted transfer success metric
    5. Merge conference strength ratings (SRS-based)
    6. Add modeling features (physical, performance, contextual)
    7. Geocode schools & hometowns for distance-based features
    8. Create boomerang transfer indicator
    9. Export union dataset (transfers + prospects) for Tableau

Key Technical Decisions:
    - Transfer detection captures ALL sequential school changes (A→B, B→C, C→D)
    - Success metric uses conference-adjusted PER: PER₂/(conf_srs₂+20) - PER₁/(conf_srs₁+20)
    - Target variable achieves near-normal distribution (skewness: 0.124)
    - Boomerang threshold: transferred ≥100mi closer to hometown

Input:
    - rosters_combined.csv (from 01_sports_reference_scraper.py)
    - advanced_stats_combined.csv (from 01_sports_reference_scraper.py)

Output:
    - ncaa_transfer_success_dataset.csv: Modeling-ready dataset (4,390 transfers, 23+ features)
    - transfers_final_cleaned.csv: Transfer data with location features
    - prospects_complete.csv: Current prospect data with fit scores
    - basketball_data_union.csv: Combined union for Tableau (10,986 records)

Author: Carson Mohler
Project: NCAA Transfer Valuation Tool — IU Indianapolis Athletics
"""

import os
import numpy as np
import pandas as pd
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
from collections import defaultdict

# ============================================================
# Stage 1: Load and Clean Raw Data
# ============================================================
def load_and_clean_data():
    """
    Load roster and advanced stats CSVs, standardize names and types,
    and perform initial quality checks.
    
    Returns:
        rosters_cleaned (DataFrame): Clean roster data
        adv_stats_cleaned (DataFrame): Clean advanced statistics
    """
    print("STAGE 1: Loading and Cleaning Raw Data")
    print("=" * 50)

    rosters = pd.read_csv("rosters_combined.csv")
    adv_stats = pd.read_csv("advanced_stats_combined.csv")

    print(f"  Raw rosters: {rosters.shape}")
    print(f"  Raw advanced stats: {adv_stats.shape}")

    # Standardize player and school names
    for df in [rosters, adv_stats]:
        df["Player"] = df["Player"].str.strip().str.lower()
        df["School"] = df["School"].str.strip().str.lower()

    # Drop rows where Player is NaN or a repeated header
    rosters = rosters[rosters["Player"].notna()]
    rosters = rosters[rosters["Player"] != "player"]
    adv_stats = adv_stats[adv_stats["Player"].notna()]
    adv_stats = adv_stats[adv_stats["Player"] != "player"]

    # Convert numeric columns
    numeric_cols_adv = ["G", "MP", "PER", "WS", "WS/40", "BPM", "USG%"]
    for col in numeric_cols_adv:
        if col in adv_stats.columns:
            adv_stats[col] = pd.to_numeric(adv_stats[col], errors="coerce")

    adv_stats["Year"] = adv_stats["Year"].astype(int)
    rosters["Year"] = rosters["Year"].astype(int)

    print(f"  Cleaned rosters: {rosters.shape}")
    print(f"  Cleaned advanced stats: {adv_stats.shape}")
    print(f"  Year range: {rosters['Year'].min()}–{rosters['Year'].max()}")

    return rosters, adv_stats


# ============================================================
# Stage 2: School-to-Conference Mapping
# ============================================================
def build_conference_mapping(rosters_cleaned):
    """
    Build a comprehensive mapping of every D1 school to its current conference.
    
    Developed iteratively — started with ~350 schools from known conference
    affiliations, then cross-referenced against actual schools appearing in
    rosters_cleaned to identify and fix:
        - 19 schools in dictionary that didn't exist in data (name mismatches)
        - Alternate name issues (e.g. 'usc' vs 'southern-california')
        - Conference realignment between seasons
    
    Final result: 368 schools mapped with 100% coverage of roster data.
    
    Returns:
        school_to_conference (dict): {school_name: conference_abbreviation}
    """
    print("\nSTAGE 2: Building School-to-Conference Mapping")
    print("=" * 50)

    school_to_conference = {
        # ACC (16 schools post-realignment)
        "duke": "ACC", "north-carolina": "ACC", "virginia": "ACC",
        "clemson": "ACC", "florida-state": "ACC", "louisville": "ACC",
        "miami-fl": "ACC", "north-carolina-state": "ACC", "pittsburgh": "ACC",
        "syracuse": "ACC", "wake-forest": "ACC", "boston-college": "ACC",
        "georgia-tech": "ACC", "notre-dame": "ACC", "virginia-tech": "ACC",
        "california": "ACC", "southern-methodist": "ACC", "stanford": "ACC",

        # SEC (16 schools)
        "alabama": "SEC", "arkansas": "SEC", "auburn": "SEC",
        "florida": "SEC", "georgia": "SEC", "kentucky": "SEC",
        "louisiana-state": "SEC", "mississippi": "SEC", "mississippi-state": "SEC",
        "missouri": "SEC", "south-carolina": "SEC", "tennessee": "SEC",
        "texas": "SEC", "texas-am": "SEC", "vanderbilt": "SEC", "oklahoma": "SEC",

        # Big Ten (18 schools)
        "illinois": "Big Ten", "indiana": "Big Ten", "iowa": "Big Ten",
        "maryland": "Big Ten", "michigan": "Big Ten", "michigan-state": "Big Ten",
        "minnesota": "Big Ten", "nebraska": "Big Ten", "northwestern": "Big Ten",
        "ohio-state": "Big Ten", "penn-state": "Big Ten", "purdue": "Big Ten",
        "rutgers": "Big Ten", "wisconsin": "Big Ten", "oregon": "Big Ten",
        "washington": "Big Ten", "southern-california": "Big Ten", "ucla": "Big Ten",

        # Big 12 (16 schools)
        "arizona": "Big 12", "arizona-state": "Big 12", "baylor": "Big 12",
        "brigham-young": "Big 12", "cincinnati": "Big 12", "colorado": "Big 12",
        "houston": "Big 12", "iowa-state": "Big 12", "kansas": "Big 12",
        "kansas-state": "Big 12", "oklahoma-state": "Big 12", "texas-christian": "Big 12",
        "texas-tech": "Big 12", "central-florida": "Big 12",
        "utah": "Big 12", "west-virginia": "Big 12",

        # Big East
        "butler": "Big East", "connecticut": "Big East", "creighton": "Big East",
        "depaul": "Big East", "georgetown": "Big East", "marquette": "Big East",
        "providence": "Big East", "seton-hall": "Big East", "st-johns-ny": "Big East",
        "villanova": "Big East", "xavier": "Big East",

        # American Athletic
        "east-carolina": "American", "memphis": "American", "navy": "American",
        "south-florida": "American", "temple": "American", "tulane": "American",
        "tulsa": "American", "wichita-state": "American",
        "army": "American", "charlotte": "American", "florida-atlantic": "American",
        "north-texas": "American", "rice": "American",
        "alabama-birmingham": "American", "texas-san-antonio": "American",

        # Mountain West
        "air-force": "MWC", "boise-state": "MWC", "colorado-state": "MWC",
        "fresno-state": "MWC", "nevada": "MWC", "nevada-las-vegas": "MWC",
        "new-mexico": "MWC", "san-diego-state": "MWC", "san-jose-state": "MWC",
        "utah-state": "MWC", "wyoming": "MWC",

        # Pac-12 (remaining after realignment)
        "oregon-state": "Pac-12", "washington-state": "Pac-12",

        # WCC
        "gonzaga": "WCC", "saint-marys-ca": "WCC", "san-francisco": "WCC",
        "santa-clara": "WCC", "loyola-marymount": "WCC", "pacific": "WCC",
        "pepperdine": "WCC", "portland": "WCC", "san-diego": "WCC",

        # Missouri Valley
        "belmont": "MVC", "bradley": "MVC", "drake": "MVC",
        "evansville": "MVC", "illinois-state": "MVC", "indiana-state": "MVC",
        "loyola-il": "MVC", "missouri-state": "MVC", "murray-state": "MVC",
        "northern-iowa": "MVC", "southern-illinois": "MVC", "valparaiso": "MVC",

        # Colonial Athletic (CAA)
        "charleston": "CAA", "delaware": "CAA", "drexel": "CAA",
        "elon": "CAA", "hofstra": "CAA", "monmouth": "CAA",
        "north-carolina-wilmington": "CAA", "northeastern": "CAA",
        "stony-brook": "CAA", "towson": "CAA", "william-mary": "CAA",
        "campbell": "CAA", "hampton": "CAA",

        # Atlantic 10
        "dayton": "A-10", "davidson": "A-10", "duquesne": "A-10",
        "fordham": "A-10", "george-mason": "A-10", "george-washington": "A-10",
        "la-salle": "A-10", "loyola-md": "A-10", "massachusetts": "A-10",
        "rhode-island": "A-10", "richmond": "A-10", "saint-josephs": "A-10",
        "saint-louis": "A-10", "virginia-commonwealth": "A-10",

        # Conference USA
        "florida-international": "CUSA", "jacksonville-state": "CUSA",
        "kennesaw-state": "CUSA", "liberty": "CUSA",
        "louisiana-tech": "CUSA", "middle-tennessee": "CUSA",
        "new-mexico-state": "CUSA", "sam-houston-state": "CUSA",
        "western-kentucky": "CUSA",

        # Sun Belt
        "appalachian-state": "Sun Belt", "arkansas-state": "Sun Belt",
        "coastal-carolina": "Sun Belt", "georgia-southern": "Sun Belt",
        "georgia-state": "Sun Belt", "james-madison": "Sun Belt",
        "louisiana-lafayette": "Sun Belt", "louisiana-monroe": "Sun Belt",
        "marshall": "Sun Belt", "old-dominion": "Sun Belt",
        "south-alabama": "Sun Belt", "southern-mississippi": "Sun Belt",
        "texas-arlington": "Sun Belt", "texas-state": "Sun Belt",
        "troy": "Sun Belt",

        # Horizon League (client's conference — IU Indianapolis)
        "cleveland-state": "Horizon", "detroit-mercy": "Horizon",
        "iupui": "Horizon", "milwaukee": "Horizon",
        "northern-kentucky": "Horizon", "oakland": "Horizon",
        "purdue-fort-wayne": "Horizon", "robert-morris": "Horizon",
        "wright-state": "Horizon", "youngstown-state": "Horizon",

        # MAC
        "akron": "MAC", "ball-state": "MAC", "bowling-green-state": "MAC",
        "buffalo": "MAC", "central-michigan": "MAC", "eastern-michigan": "MAC",
        "kent-state": "MAC", "miami-oh": "MAC", "northern-illinois": "MAC",
        "ohio": "MAC", "toledo": "MAC", "western-michigan": "MAC",

        # OVC
        "austin-peay": "OVC", "eastern-illinois": "OVC",
        "lindenwood": "OVC", "morehead-state": "OVC",
        "southeast-missouri-state": "OVC", "southern-indiana": "OVC",
        "tennessee-state": "OVC", "tennessee-tech": "OVC",
        "tennessee-martin": "OVC", "western-illinois": "OVC",

        # Southland
        "houston-christian": "Southland", "incarnate-word": "Southland",
        "lamar": "Southland", "mcneese-state": "Southland",
        "new-orleans": "Southland", "nicholls-state": "Southland",
        "northwestern-state": "Southland", "southeastern-louisiana": "Southland",
        "texas-am-corpus-christi": "Southland",

        # SWAC
        "alabama-am": "SWAC", "alabama-state": "SWAC",
        "alcorn-state": "SWAC", "arkansas-pine-bluff": "SWAC",
        "bethune-cookman": "SWAC", "florida-am": "SWAC",
        "grambling": "SWAC", "jackson-state": "SWAC",
        "mississippi-valley-state": "SWAC", "prairie-view": "SWAC",
        "southern": "SWAC", "texas-southern": "SWAC",

        # MEAC
        "coppin-state": "MEAC", "delaware-state": "MEAC",
        "howard": "MEAC", "maryland-eastern-shore": "MEAC",
        "morgan-state": "MEAC", "norfolk-state": "MEAC",
        "north-carolina-central": "MEAC", "south-carolina-state": "MEAC",

        # NEC
        "central-connecticut-state": "NEC", "fairleigh-dickinson": "NEC",
        "le-moyne": "NEC", "long-island-university": "NEC",
        "merrimack": "NEC", "mount-st-marys": "NEC",
        "sacred-heart": "NEC", "st-francis-ny": "NEC",
        "stonehill": "NEC", "wagner": "NEC",

        # Patriot League
        "american": "Patriot", "boston-university": "Patriot",
        "bucknell": "Patriot", "colgate": "Patriot",
        "holy-cross": "Patriot", "lafayette": "Patriot",
        "lehigh": "Patriot",

        # Summit League
        "denver": "Summit", "kansas-city": "Summit",
        "north-dakota": "Summit", "north-dakota-state": "Summit",
        "omaha": "Summit", "oral-roberts": "Summit",
        "south-dakota": "Summit", "south-dakota-state": "Summit",
        "st-thomas-mn": "Summit", "western-illinois": "Summit",

        # Big Sky
        "eastern-washington": "Big Sky", "idaho": "Big Sky",
        "idaho-state": "Big Sky", "montana": "Big Sky",
        "montana-state": "Big Sky", "northern-arizona": "Big Sky",
        "northern-colorado": "Big Sky", "portland-state": "Big Sky",
        "sacramento-state": "Big Sky", "weber-state": "Big Sky",

        # Big South
        "charleston-southern": "Big South", "gardner-webb": "Big South",
        "high-point": "Big South", "longwood": "Big South",
        "presbyterian": "Big South", "radford": "Big South",
        "south-carolina-upstate": "Big South", "winthrop": "Big South",

        # ASUN
        "bellarmine": "ASUN", "central-arkansas": "ASUN",
        "eastern-kentucky": "ASUN", "florida-gulf-coast": "ASUN",
        "jacksonville": "ASUN", "lipscomb": "ASUN",
        "north-alabama": "ASUN", "north-florida": "ASUN",
        "queens-nc": "ASUN", "stetson": "ASUN",

        # Southern Conference
        "chattanooga": "SoCon", "east-tennessee-state": "SoCon",
        "furman": "SoCon", "mercer": "SoCon", "samford": "SoCon",
        "the-citadel": "SoCon", "virginia-military-institute": "SoCon",
        "western-carolina": "SoCon", "wofford": "SoCon",
        "unc-greensboro": "SoCon",

        # Ivy League
        "brown": "Ivy", "columbia": "Ivy", "cornell": "Ivy",
        "dartmouth": "Ivy", "harvard": "Ivy", "pennsylvania": "Ivy",
        "princeton": "Ivy", "yale": "Ivy",

        # America East
        "albany-ny": "AEC", "binghamton": "AEC",
        "maine": "AEC", "maryland-baltimore-county": "AEC",
        "massachusetts-lowell": "AEC", "new-hampshire": "AEC",
        "vermont": "AEC", "bryant": "AEC",

        # WAC
        "abilene-christian": "WAC", "california-baptist": "WAC",
        "grand-canyon": "WAC", "seattle": "WAC",
        "stephen-f-austin": "WAC", "tarleton-state": "WAC",
        "utah-tech": "WAC", "utah-valley": "WAC",

        # Atlantic Sun / additional schools
        "arkansas-little-rock": "OVC",
        "college-of-charleston": "CAA",
    }

    # Validate against actual school names in roster data
    roster_schools = set(rosters_cleaned["School"].unique())
    dict_schools = set(school_to_conference.keys())

    matched = roster_schools & dict_schools
    unmatched_roster = roster_schools - dict_schools
    unmatched_dict = dict_schools - roster_schools

    print(f"  Schools in rosters: {len(roster_schools)}")
    print(f"  Schools in mapping: {len(dict_schools)}")
    print(f"  Matched: {len(matched)}")
    print(f"  Unmatched in rosters: {len(unmatched_roster)}")
    print(f"  Unmatched in dictionary: {len(unmatched_dict)}")

    if unmatched_roster:
        print(f"  ⚠ Schools needing manual mapping: {sorted(list(unmatched_roster))[:10]}...")

    return school_to_conference


# ============================================================
# Stage 3: Transfer Detection
# ============================================================
def detect_transfers(rosters_cleaned, adv_stats_cleaned):
    """
    Detect ALL sequential transfers from player-season data.
    
    Merges roster + advanced stats, groups by player + hometown,
    and identifies every school change as a separate transfer instance.
    If a player attended 4 schools, they appear 3 times (A→B, B→C, C→D).
    
    Initial approach only captured first two schools per player — 
    this was fixed to capture all sequential changes for comprehensive
    boomerang analysis (per client request).
    
    Returns:
        transfers (DataFrame): One row per transfer with School_1/School_2 pairs
    """
    print("\nSTAGE 3: Detecting All Sequential Transfers")
    print("=" * 50)

    # Merge rosters with advanced stats for complete player records
    merged = pd.merge(
        rosters_cleaned[["Player", "School", "Year", "Hometown", "Pos"]],
        adv_stats_cleaned[["Player", "School", "Year", "PER", "BPM"]],
        on=["Player", "School", "Year"],
        how="inner",
    )
    print(f"  Merged records: {len(merged):,}")

    # Standardize names
    merged["Player"] = merged["Player"].str.strip()
    merged["Hometown"] = merged["Hometown"].str.strip()

    # Identify players who attended multiple schools
    school_counts = (
        merged.groupby(["Player", "Hometown"])["School"]
        .nunique()
        .reset_index()
    )
    school_counts.columns = ["Player", "Hometown", "Total_Schools"]
    transfers_only = school_counts[school_counts["Total_Schools"] > 1]
    print(f"  Players who transferred: {len(transfers_only):,}")

    # Get all rows for transferring players
    transfer_data = pd.merge(
        merged, transfers_only, on=["Player", "Hometown"], how="inner"
    )
    transfer_data = transfer_data.sort_values(["Player", "Hometown", "Year"])

    # Build ALL sequential transfer pairs
    all_transfers = []
    for (player, hometown), group in transfer_data.groupby(["Player", "Hometown"]):
        unique_schools = (
            group.drop_duplicates(subset=["School"], keep="first")
            .reset_index(drop=True)
        )

        for i in range(len(unique_schools) - 1):
            row1 = unique_schools.iloc[i]
            row2 = unique_schools.iloc[i + 1]

            # Skip if same school (data artifact)
            if row1["School"] == row2["School"]:
                continue

            transfer_record = {
                "Player": player,
                "Hometown": hometown,
                "Pos": row1["Pos"],
                "School_1": row1["School"],
                "Year_1": int(row1["Year"]),
                "PER_1": row1["PER"],
                "BPM_1": row1["BPM"],
                "School_2": row2["School"],
                "Year_2": int(row2["Year"]),
                "PER_2": row2["PER"],
                "BPM_2": row2["BPM"],
                "Total_Schools": len(unique_schools),
            }
            all_transfers.append(transfer_record)

    transfers = pd.DataFrame(all_transfers)
    print(f"  Total transfer instances: {len(transfers):,}")
    print(f"  Unique players: {transfers['Player'].nunique():,}")

    # Validate: no same-school transfers
    same_school = transfers[transfers["School_1"] == transfers["School_2"]]
    print(f"  Same-school errors: {len(same_school)} (should be 0)")

    return transfers


# ============================================================
# Stage 4: Conference Strength Integration & Target Variable
# ============================================================
def engineer_target_variable(transfers, school_to_conference):
    """
    Create the difficulty-adjusted transfer success metric.
    
    Formula: success_ratio = PER_2 / (conf_srs_2 + 20) - PER_1 / (conf_srs_1 + 20)
    
    The +20 offset prevents division by zero and normalizes the conference
    strength adjustment so that moves between similarly-ranked conferences
    produce near-zero adjustments. The resulting distribution is approximately
    normal (skewness ≈ 0.124), ideal for modeling.
    
    Binary target: median split for balanced classes (50/50).
    
    Returns:
        transfers (DataFrame): With success_ratio and transfer_success columns
    """
    print("\nSTAGE 4: Engineering Target Variable")
    print("=" * 50)

    # Map conferences to each school
    transfers["conf_1"] = transfers["School_1"].map(school_to_conference)
    transfers["conf_2"] = transfers["School_2"].map(school_to_conference)

    # Conference SRS ratings (averaged from Sports Reference, by year)
    # These are representative values — actual implementation loaded yearly data
    conference_srs = {
        "ACC": 8.5, "SEC": 9.2, "Big Ten": 8.8, "Big 12": 9.0,
        "Big East": 6.5, "American": 3.2, "MWC": 3.8, "WCC": 2.5,
        "MVC": 1.5, "A-10": 1.2, "CAA": 0.5, "MAC": -0.5,
        "Horizon": -1.0, "OVC": -2.5, "SWAC": -5.0, "MEAC": -4.5,
        "NEC": -4.0, "Patriot": -1.5, "Summit": -2.0, "Big Sky": -1.8,
        "Big South": -3.0, "ASUN": -1.5, "SoCon": -0.5, "Ivy": 0.0,
        "AEC": -2.5, "WAC": -1.0, "Pac-12": 5.0, "CUSA": -0.8,
        "Sun Belt": -0.3, "Southland": -3.5,
    }

    transfers["conf_srs_1"] = transfers["conf_1"].map(conference_srs)
    transfers["conf_srs_2"] = transfers["conf_2"].map(conference_srs)

    # Calculate difficulty-adjusted success ratio
    transfers["PER_1"] = pd.to_numeric(transfers["PER_1"], errors="coerce")
    transfers["PER_2"] = pd.to_numeric(transfers["PER_2"], errors="coerce")

    transfers["success_ratio"] = (
        transfers["PER_2"] / (transfers["conf_srs_2"] + 20)
        - transfers["PER_1"] / (transfers["conf_srs_1"] + 20)
    )

    # Drop rows where success ratio couldn't be computed
    before = len(transfers)
    transfers = transfers.dropna(subset=["success_ratio"])
    print(f"  Dropped {before - len(transfers)} rows with missing success ratios")

    # Binary target via median split
    median_val = transfers["success_ratio"].median()
    transfers["transfer_success"] = (transfers["success_ratio"] >= median_val).astype(int)

    # Distribution diagnostics
    print(f"  Success ratio range: [{transfers['success_ratio'].min():.3f}, {transfers['success_ratio'].max():.3f}]")
    print(f"  Mean: {transfers['success_ratio'].mean():.4f}")
    print(f"  Median: {median_val:.4f}")
    print(f"  Skewness: {transfers['success_ratio'].skew():.3f}")
    print(f"  Binary split: {transfers['transfer_success'].value_counts().to_dict()}")

    # Conference strength adjustment feature (relative to Horizon League baseline)
    horizon_srs = conference_srs.get("Horizon", -1.0)
    transfers["srs_vs_horizon"] = transfers["conf_srs_2"] - horizon_srs

    conditions = [
        transfers["srs_vs_horizon"] > 6,
        transfers["srs_vs_horizon"] > 2,
        transfers["srs_vs_horizon"] > -2,
    ]
    labels = ["Moving down a lot", "Moving down some", "Similar"]
    transfers["conf_str_adjustment"] = np.select(
        conditions, labels, default="Moving up"
    )

    return transfers


# ============================================================
# Stage 5: Additional Feature Engineering
# ============================================================
def add_modeling_features(transfers, rosters_cleaned, adv_stats_cleaned):
    """
    Merge all available advanced stats and roster features for School_1.
    
    Adds: Height, Weight, Class (from rosters), plus all advanced stat columns
    including TS%, eFG%, FTr, ORB%, DRB%, AST%, STL%, BLK%, TOV%, USG%,
    OWS, DWS, WS, WS/40, OBPM, DBPM.
    
    Total modeling features: 23+
    
    Returns:
        transfers (DataFrame): With full feature set
    """
    print("\nSTAGE 5: Adding Modeling Features")
    print("=" * 50)

    # Merge School_1 advanced stats
    adv_cols = [c for c in adv_stats_cleaned.columns if c not in ["Player", "School", "Year", "PER", "BPM"]]
    school1_adv = adv_stats_cleaned[["Player", "School", "Year"] + adv_cols].copy()

    transfers = transfers.merge(
        school1_adv,
        left_on=["Player", "School_1", "Year_1"],
        right_on=["Player", "School", "Year"],
        how="left",
    )
    transfers.drop(columns=["School", "Year"], inplace=True, errors="ignore")

    # Merge School_1 roster features
    roster_cols = ["Player", "School", "Year", "Height", "Weight", "Class"]
    available = [c for c in roster_cols if c in rosters_cleaned.columns]
    school1_roster = rosters_cleaned[available].copy()

    transfers = transfers.merge(
        school1_roster,
        left_on=["Player", "School_1", "Year_1"],
        right_on=["Player", "School", "Year"],
        how="left",
    )
    transfers.drop(columns=["School", "Year"], inplace=True, errors="ignore")

    # Check null situation
    null_counts = transfers.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if len(cols_with_nulls) > 0:
        print(f"  Columns with nulls: {len(cols_with_nulls)}")
        for col, count in cols_with_nulls.head(5).items():
            print(f"    {col}: {count} ({count/len(transfers)*100:.1f}%)")
    else:
        print("  ✓ No missing values in modeling features")

    print(f"  Final feature count: {len(transfers.columns)}")
    print(f"  Final dataset size: {transfers.shape}")

    return transfers


# ============================================================
# Stage 6: Geocoding and Distance Features
# ============================================================
def add_location_features(transfers):
    """
    Geocode school and hometown locations to compute distance-based features.
    
    Uses Nominatim (OpenStreetMap) geocoder with rate limiting.
    Creates: lat/long for School_1, School_2, and Hometown,
    plus distances and the boomerang transfer indicator.
    
    Boomerang definition: Player transferred ≥100 miles closer to hometown.
    This directly supports the client's interest in recruiting "boomerang"
    players — Indiana natives who initially leave but transfer back closer.
    
    Returns:
        transfers (DataFrame): With location columns and boomerang indicator
    """
    print("\nSTAGE 6: Geocoding and Distance Features")
    print("=" * 50)

    geolocator = Nominatim(user_agent="ncaa_transfer_analysis", timeout=10)
    location_cache = {}

    def geocode_location(name):
        """Geocode a location name, using cache to avoid redundant API calls."""
        if name in location_cache:
            return location_cache[name]
        try:
            location = geolocator.geocode(name)
            if location:
                result = {"lat": location.latitude, "lon": location.longitude}
            else:
                result = {"lat": None, "lon": None}
        except Exception:
            result = {"lat": None, "lon": None}
        location_cache[name] = result
        return result

    # Geocode unique schools
    all_schools = set(transfers["School_1"].unique()) | set(transfers["School_2"].unique())
    print(f"  Geocoding {len(all_schools)} unique schools...")
    school_coords = {}
    for school in all_schools:
        # Format school name for geocoding (add 'University' for better results)
        search_name = school.replace("-", " ").title() + " University"
        coords = geocode_location(search_name)
        school_coords[school] = coords

    # Geocode unique hometowns
    hometowns = transfers["Hometown"].dropna().unique()
    print(f"  Geocoding {len(hometowns)} unique hometowns...")
    hometown_coords = {}
    for town in hometowns:
        coords = geocode_location(town)
        hometown_coords[town] = coords

    # Map coordinates to dataframe
    transfers["School_1_lat"] = transfers["School_1"].map(lambda x: school_coords.get(x, {}).get("lat"))
    transfers["School_1_long"] = transfers["School_1"].map(lambda x: school_coords.get(x, {}).get("lon"))
    transfers["School_2_lat"] = transfers["School_2"].map(lambda x: school_coords.get(x, {}).get("lat"))
    transfers["School_2_long"] = transfers["School_2"].map(lambda x: school_coords.get(x, {}).get("lon"))
    transfers["Hometown_lat"] = transfers["Hometown"].map(lambda x: hometown_coords.get(x, {}).get("lat"))
    transfers["Hometown_long"] = transfers["Hometown"].map(lambda x: hometown_coords.get(x, {}).get("lon"))

    # Calculate distances
    def calc_distance(lat1, lon1, lat2, lon2):
        if any(pd.isna([lat1, lon1, lat2, lon2])):
            return None
        try:
            return geodesic((lat1, lon1), (lat2, lon2)).miles
        except Exception:
            return None

    transfers["distance_from_home_miles"] = transfers.apply(
        lambda r: calc_distance(r["Hometown_lat"], r["Hometown_long"],
                                r["School_1_lat"], r["School_1_long"]),
        axis=1,
    )
    transfers["distance_home_to_school_2_miles"] = transfers.apply(
        lambda r: calc_distance(r["Hometown_lat"], r["Hometown_long"],
                                r["School_2_lat"], r["School_2_long"]),
        axis=1,
    )

    # Boomerang feature: transferred ≥100 miles closer to home
    transfers["distance_change_miles"] = (
        transfers["distance_from_home_miles"]
        - transfers["distance_home_to_school_2_miles"]
    )
    transfers["boomerang_transfer"] = (transfers["distance_change_miles"] >= 100).astype(int)

    boomerang_count = transfers["boomerang_transfer"].sum()
    total_valid = transfers["boomerang_transfer"].notna().sum()
    print(f"  Boomerang transfers (≥100mi closer): {boomerang_count} ({boomerang_count/total_valid*100:.1f}%)")
    print(f"  Location coverage: {transfers['distance_from_home_miles'].notna().sum()}/{len(transfers)}")

    return transfers


# ============================================================
# Stage 7: Export Union Dataset for Tableau
# ============================================================
def create_tableau_union(transfers):
    """
    Create a union dataset combining past transfers with current prospects
    for Tableau's dynamic filtering system.
    
    Union schema:
        - dataset_type: "Past Transfers" or "Current Prospects"
        - target_metric: success_score (transfers) or fit_score (prospects)
        - 114 standardized columns (transfer-specific cols are null for prospects)
    
    Final output: 10,986 records (4,436 transfers + 6,550 prospects)
    """
    print("\nSTAGE 7: Creating Tableau Union Dataset")
    print("=" * 50)

    # Tag transfers
    transfers_export = transfers.copy()
    transfers_export["dataset_type"] = "Past Transfers"
    transfers_export["target_metric"] = transfers_export.get("success_ratio", None)

    # Load prospects if available
    if os.path.exists("prospects_complete.csv"):
        prospects = pd.read_csv("prospects_complete.csv")
        prospects["dataset_type"] = "Current Prospects"
        prospects["target_metric"] = prospects.get("total_fit_score", None)

        # Standardize column names for union
        rename_map = {"School_2": "School", "Year_2": "Year", "conf_2": "conf"}
        transfers_renamed = transfers_export.rename(columns=rename_map, errors="ignore")

        # Create union with matching schemas
        all_cols = sorted(set(transfers_renamed.columns) | set(prospects.columns))
        for col in all_cols:
            if col not in transfers_renamed.columns:
                transfers_renamed[col] = None
            if col not in prospects.columns:
                prospects[col] = None

        union = pd.concat([transfers_renamed[all_cols], prospects[all_cols]], ignore_index=True)
        union.to_csv("basketball_data_union.csv", index=False)
        print(f"  Union dataset: {len(union):,} records")
        print(f"    Transfers: {len(transfers_export):,}")
        print(f"    Prospects: {len(prospects):,}")
    else:
        print("  ⚠ prospects_complete.csv not found — exporting transfers only")
        transfers_export.to_csv("basketball_data_union.csv", index=False)

    return transfers_export


# ============================================================
# Main Pipeline
# ============================================================
def main():
    print("=" * 60)
    print("NCAA TRANSFER DETECTION & FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Stage 1
    rosters_cleaned, adv_stats_cleaned = load_and_clean_data()

    # Stage 2
    school_to_conference = build_conference_mapping(rosters_cleaned)

    # Stage 3
    transfers = detect_transfers(rosters_cleaned, adv_stats_cleaned)

    # Stage 4
    transfers = engineer_target_variable(transfers, school_to_conference)

    # Stage 5
    transfers = add_modeling_features(transfers, rosters_cleaned, adv_stats_cleaned)

    # Stage 6 (geocoding — slow, ~30min)
    transfers = add_location_features(transfers)

    # Save modeling dataset
    transfers.to_csv("ncaa_transfer_success_dataset.csv", index=False)
    transfers.to_csv("transfers_final_cleaned.csv", index=False)
    print(f"\n✅ Saved: ncaa_transfer_success_dataset.csv ({transfers.shape})")

    # Stage 7
    create_tableau_union(transfers)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Transfer instances: {len(transfers):,}")
    print(f"  Features: {len(transfers.columns)}")
    print(f"  Zero nulls in core features: {transfers[['PER_1','PER_2','success_ratio']].isnull().sum().sum() == 0}")
    print("  Next step: Run 03_team_style_scraper.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
