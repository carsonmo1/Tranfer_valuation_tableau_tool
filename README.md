# NCAA Transfer Portal Valuation Tool

An end-to-end analytics pipeline built for **IU Indianapolis Athletics** to evaluate transfer portal decisions and estimate NIL market value for incoming players. Developed as a capstone project for the M.S. in Data Science program.

🏀 **[View Interactive Dashboard on Tableau Public](https://public.tableau.com/app/profile/tyler.p6223/viz/nil_valuation/LandingPage)**

---

## Dashboard

The tool has two components, accessible from the landing page:

![Landing Page](images/landing_page.png)

### Successful Transfer Model

A data-driven model for evaluating whether a transfer is likely to succeed, built on **4,400+ historical transfer records** (2020–2025). Users can filter by year, position, conference, PER range, and success outcome to explore patterns in transfer performance.

![Transfer Success Model](images/transfer_model.png)

**How success is defined:** Raw PER improvement doesn't account for the difficulty of the competition a player faces. A player whose PER drops from 18 to 15 after moving from a mid-major to the SEC may have actually improved in context. The success metric adjusts for this:

```
success = PER₂ / (conference_SRS₂ + 20) − PER₁ / (conference_SRS₁ + 20)
```

Where `conference_SRS` is the Simple Rating System strength of the player's conference (sourced from Sports Reference). The +20 offset normalizes the adjustment so that lateral conference moves produce near-zero corrections. The resulting distribution is approximately normal (skewness: 0.124), and the binary target is split at the median for balanced classification.

### NIL Valuation Model

An interactive estimator that takes player attributes (recruiting rating, social media following, per-game stats, school tier, distance from home) and outputs a projected NIL value range.

![NIL Valuation Model](images/nil_valuation.png)

## Important: Data Limitations

The NIL valuation component is a **framework and template**, not a calibrated predictive model. This is an honest reflection of the current state of the industry:

- **No public NIL deal data exists.** Unlike player performance stats, actual NIL contract values are private. There is no public dataset of what players have been paid, making it impossible to train or validate a valuation model against real outcomes.
- **The client did not provide proprietary valuation data.** Without ground-truth deal values, the dollar figures in the valuation tool are based on reasonable assumptions about factor weighting rather than empirical calibration.
- **The transfer success model is fully data-backed.** The success classification uses real performance data (PER, BPM) from ~40,000 player-season records and real conference strength ratings. This is the analytical core of the project.
- **This mirrors a real industry problem.** Any NIL valuation tool operating without private deal data faces the same constraint. The value of this project is the pipeline architecture and the success metric methodology — both of which would plug directly into a production system once real valuation data becomes available.

The tool was designed so that if the athletics department later provides actual NIL deal data, the valuation weights can be recalibrated without rebuilding the pipeline.

---

## ETL Pipeline

My primary contribution was the full data pipeline — from raw web scraping through feature engineering to the Tableau-ready union dataset. The pipeline is organized into four scripts:

| Script | Purpose | Output |
|--------|---------|--------|
| `01_sports_reference_scraper.py` | Scrape ~40K player-season records (rosters + advanced stats, 2020–2025) from Sports Reference using Selenium | `rosters_combined.csv`, `advanced_stats_combined.csv` |
| `02_transfer_detection_cleaning.py` | Clean data, map 368 schools to conferences, detect all sequential transfers, engineer success metric, geocode locations, identify boomerang transfers | `ncaa_transfer_success_dataset.csv`, `basketball_data_union.csv` |
| `03_team_style_scraper.py` | Scrape team-level offensive and defensive play style data (1,808 team-seasons × 5 years) from a subscription scouting platform | `team_stats/`, `team_stats_d/` (3,616 files) |
| `04_team_style_processing.py` | Consolidate team files, match team names across datasets (96%+ match rate), z-score normalize features, compute style-fit scores | `synergy_consolidated.csv`, `transfers_with_style_fit.csv` |

### Key Technical Challenges

- **Transfer detection logic:** Initial approach only captured a player's first and last school. Rewrote to detect all sequential school changes (A→B, B→C, C→D) for complete transfer chain tracking, which was necessary for accurate boomerang analysis.
- **School-to-conference mapping:** Built a 368-school dictionary and validated it against the actual roster data. Found 19 name mismatches and multiple conference realignment edge cases that required manual correction.
- **Team name matching:** The scouting platform uses mascot-based names (e.g., "Duke Blue Devils") while Sports Reference uses school-based names (e.g., "duke"). Multi-pass matching with mascot removal, substring matching, and 50+ hand-verified manual mappings achieved 96%+ coverage.
- **Conference strength adjustment:** The +20 offset in the success formula was determined empirically to produce a near-normal target distribution, avoiding the skew that raw PER differentials produce when comparing across conference tiers.
- **Boomerang transfers:** Geocoded all schools and hometowns to compute distances and flag players who transferred ≥100 miles closer to home — a recruiting pattern the client specifically wanted to identify for Indiana-native players.

---

## Data Sources

- **Sports Reference** — Player rosters, advanced statistics (PER, BPM, WS), and conference SRS ratings
- **Subscription scouting platform** — Team-level offensive/defensive play style data (play type distributions, PPP, scheme usage)
- **Nominatim/OpenStreetMap** — Geocoding for distance calculations

Final union dataset: **10,986 records** (4,436 past transfers + 6,550 current prospects) with 23+ features.

---

## Tech Stack

**ETL & Analysis:** Python, pandas, NumPy, Selenium, BeautifulSoup, geopy

**Visualization:** Tableau

**Key Libraries:** geopy (geocoding/distance), pickle (session persistence for long scrapes), re (name standardization)

---

## Team

- **Carson Mohler** — ETL pipeline, data engineering, success metric design, feature engineering
- **Tyler P.** — Tableau dashboard design and visualization

Built for IU Indianapolis Athletics Department, 2025.
