# Competitor Demand Prediction Using Job Postings

CadetX virtual work experience (NLP · Forecasting · Competitive Intelligence), individual track.
Author: Abdul-Haque Mohammed

Predicts competitor hiring demand, skill trends and market direction from public job postings.

| Role | Company | Source |
|---|---|---|
| Main specialist | OpenAI | Ashby public Job Posting API |
| Comparison | Anthropic | Greenhouse Job Board API |
| Comparison | Databricks | Greenhouse Job Board API |
| Comparison | NVIDIA | Workday public job search (frozen at 16 Nov: blocked by a bot check, no longer collected) |

## Structure
- `docs/` task write-ups and legal checks
- `src/collect.py` takes one snapshot of the job boards (checks robots.txt, removes personal data, waits on HTTP 429 and retries at most once). NVIDIA is skipped (`FROZEN`), with the reason logged
- `src/snapshot_check.py` compares each snapshot with the company's previous one and flags stale (identical) snapshots in `docs/snapshot_checks.csv`
- `src/build_dataset.py` merges snapshots and tracks each job over time (first/last seen, open/closed)
- `src/preprocess.py` removes boilerplate, flags non-English postings, builds NLP-ready text and seniority levels
- `src/extract_skills.py` + `src/skill_taxonomy.py` extract skills (shared 158-skill taxonomy), role categories and feature tables
- `src/trends.py` weekly and monthly new-role series (raw, unique, survivorship-adjusted), snapshot flows, velocity and role growth tables
- `src/compare.py` shared four-company comparison (skills, role mix, velocity, tech stack, strategic gaps; reports the share gap against Task 4 as a drift metric)
- `src/forecast.py` 8-week forecasts of weekly new roles (model comparison by rolling-origin backtest)
- `src/similarity.py` company similarity on six views (skills, role mix, tech stack, hiring trends, TF-IDF, sentence embeddings) with bootstrap intervals, role-matched similarity and role clusters
- `scripts/` twice-weekly snapshot schedule (macOS launchd)
- `notebooks/` analysis
- `data/raw/`, `data/interim/` raw snapshots and merged table (git-ignored: copyrighted job text, kept local; available to the mentor on request)
- `data/sample/` 20-row sample per company (descriptions cut to 300 characters) and snapshot counts
- `data/processed/` derived features and trend tables: skills per posting, skill matrix, frequencies, weekly/monthly postings, snapshot flows, velocity (no job text, committed)
- `weekly_logs/` weekly progress notes

## Progress
| Task | Status |
|---|---|
| 1. Data Sources & Legal | Done ([docs](docs/TASK1_data_sources_and_legal.md)) |
| 2. Data Collection | Done ([report](docs/TASK2_data_collection_report.md)), snapshots ongoing Mon/Thu |
| 3. NLP Preprocessing | Done ([report](docs/TASK3_preprocessing.md), [notebook](notebooks/03_preprocessing.ipynb)) |
| 4. Skill Extraction | Done ([report](docs/TASK4_skill_extraction.md), [notebook](notebooks/04_skills.ipynb)) |
| 5. Hiring Trend Analysis | Done ([report](docs/TASK5_hiring_trends.md), [notebook](notebooks/05_trends.ipynb)); snapshots and trend tables keep refreshing Mon/Thu |
| 6. Competitor Comparison | Done ([report](docs/TASK6_competitor_comparison.md), [notebook](notebooks/06_comparison.ipynb)) |
| 7. Demand Forecasting | Done ([report](docs/TASK7_forecasting.md), [notebook](notebooks/07_forecasting.ipynb)); rerun after new snapshots |
| 8. Company Similarity | Done ([report](docs/TASK8_similarity.md), [notebook](notebooks/08_similarity.ipynb)); rerun after `compare.py` |
| 9-10 | Not started |

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/collect.py          # one snapshot, then the stale-snapshot check (NVIDIA skipped: frozen)
python src/build_dataset.py    # merge snapshots, print data-quality checks
python src/preprocess.py       # clean text for NLP (Task 3)
python src/extract_skills.py   # skills and feature tables (Task 4)
python src/trends.py           # hiring trend tables (Task 5)
python src/compare.py          # competitor comparison tables (Task 6)
python src/forecast.py         # 8-week forecasts and backtest (Task 7)
python src/similarity.py       # company similarity (Task 8; run after compare.py; first run downloads a ~90 MB embedding model)
```
