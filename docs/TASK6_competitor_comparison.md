# Task 6: Competitor Comparison

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 23 November 2026, figures refreshed 8 December 2026: figures are to 30 Nov (NVIDIA to 16 Nov). Tables refresh with every Mon/Thu snapshot; see section 8

## 1. Summary

`src/compare.py` compares OpenAI (main), Anthropic, Databricks and NVIDIA in **one shared framework**, applied identically to all four, using only the Task 4 and Task 5 tables. It covers skills, role categories, hiring velocity, tech-stack patterns, seniority and strategic gaps. Walkthrough with charts: `notebooks/06_comparison.ipynb`.

| | Skill lane | Hiring mix | Velocity (snapshot flows) |
|---|---|---|---|
| OpenAI | Go-to-market (33% of roles) and security (12%), both above peers; infrastructure skills (observability, distributed systems); light on named tools (3.0 skills per role) | Balanced: Software Eng 26%, Solutions & Field 15%, Sales 13% | Open roles +7.2%, bucket high |
| Anthropic | ML and AI safety; closest to OpenAI | Balanced: Sales 21%, Software Eng 21% | Open roles -6.9%, medium |
| Databricks | Cloud, data engineering | Concentrated: Solutions & Field 41% | Open roles -3.5%, low |
| NVIDIA | GPU, hardware, C++ | Software Eng 40%, Hardware 21% | Open roles -2.4%, medium (provisional) |

## 2. Method

**Population.** Open roles (`job_status == active`): 876 OpenAI, 624 Anthropic, 891 Databricks, 2,690 NVIDIA. This describes demand today. Shares are per posting, as in Task 4 (one role posted in several cities counts per posting). Task 4's shares use every posting seen, so open-role shares differ by up to 2.1 points for skills and 2.7 for categories; `compare.py` checks both stay under 3.

| Dimension | Definition | Source |
|---|---|---|
| Skill categories | Share of open roles asking for at least one skill in the category | `job_skills.csv` |
| Common skill | At least 5% of open roles at every company | `skill_matrix.csv` |
| Distinctive skill | At least 5% at one company and at least 2x the mean of the other three | `skill_matrix.csv` |
| Role mix | Share of open roles per `role_category`; concentration = top-3 share and HHI | `job_skills.csv` |
| Velocity | Snapshot flows first (open-stock change, opened and closed per week, new-role rate as % of open roles, bucket). Posting-date growth second | `velocity_summary.csv`, `snapshot_flows.csv`, `weekly_postings.csv` |
| Role growth | Adjusted growth, last 8 vs previous 8 weeks, and its tercile bucket | `role_velocity.csv` |
| Tech stack | Share of open roles per skill group, from `tech_stack_tags` (no concept or business skills); cloud mix = share of cloud-tagged roles naming each provider | `job_skills.csv` |
| Seniority | Title-based level, grouped (see limitations) | `job_skills.csv` |
| Similarity | Cosine similarity of share vectors (skills, skill categories, role categories) | derived |
| Below peers | Share at most 0.5x the mean of the other three, where those three average at least 10% | derived |
| White space | Skill categories at or below 10% at all four; role categories or skills whose adjusted growth is positive at all four | `role_velocity.csv`, `emerging_skills.csv` |

Thresholds are fixed round numbers (constants at the top of `compare.py`), not tuned to give a particular count.

## 3. Validation

- Role shares sum to 1 per company; category shares lie in [0, 1]; all four companies appear in every table.
- Open-role skill and category shares agree with Task 4 within 3 points (largest 2.1 and 2.7).
- NVIDIA flows are marked provisional (`flows_provisional`): one 12-day interval, because none of its snapshots from 19 Nov to 30 Nov was collected (a read timeout on 19 Nov, then HTTP 429 every time, not retried by rule).
- I read the distinctive-skill lists. They match the Task 4 fingerprints: Databricks cloud and Spark, NVIDIA GPU, CUDA and HPC, Anthropic AI safety.

## 4. Outputs (`data/processed/`, all committed: no description text)

| File | What | Used in |
|---|---|---|
| `comparison_scorecard.csv` | One row per company, one column per headline metric (skills, role mix, tech stack, seniority, velocity, similarity to OpenAI, gap count) | Tasks 8, 9, 10 |
| `comparison_skills.csv` | Long: company x skill: `postings`, `share`, `others_mean_share`, `rank`, `scope` (common, distinctive, other) | Tasks 8, 9 |
| `comparison_categories.csv` | Long: company x skill category: `share`, `others_mean`, `gap_pp` (points vs the other three) | Tasks 8, 9 |
| `comparison_roles.csv` | Long: company x role category: `share`, `open_roles`, `gap_pp`, `new_roles_per_week_last8`, `growth_pct_adjusted`, `growth_bucket` | Tasks 7, 9 |
| `comparison_tech_stack.csv` | Long: company x tech group or cloud provider (`kind`): `postings`, `share_of_open`, `share_of_tech_roles`, `share_of_cloud_roles`, `top_tags` | Tasks 8, 9 |
| `comparison_velocity.csv` | One row per company: flows, churn, new-role rate, bucket, posting-date growth, `flows_provisional`, `growth_confidence` | Tasks 7, 9 |
| `comparison_similarity.csv` | Long: company pair x view: cosine similarity | Task 8 |
| `distinctive_skills.csv` | Skills one company asks for at least 2x more than the others, with `ratio_to_others` | Task 9 |
| `strategic_gaps.csv` | `gap_type` (below_peers, white_space_thin, white_space_all_growing) by item and company | Task 9 |

`share` is a fraction of that company's open roles (0.3 = 30%). `gap_pp` is the company's share minus the mean of the other three, in percentage points. The tables join to Task 5 on `company_name`.

## 5. How OpenAI compares

| Dimension | OpenAI | Against the other three |
|---|---|---|
| Top skills | Go-to-market 30%, Python 25%, AI agents 17%, observability 16%, distributed systems 15% | Few named tools: 3.0 skills per role, against 3.9 (Anthropic), 6.3 (Databricks), 6.9 (NVIDIA) |
| Closest peer | Anthropic: skill similarity 0.85, role-mix similarity 0.94 | Databricks 0.55 and NVIDIA 0.53 on skills |
| Distinctive skills | 2: JavaScript 10%, incident response 7% | Anthropic has 6, Databricks 21, NVIDIA 27. Evals (8% of OpenAI's roles) is no longer distinctive: it is under 2x the other three's mean |
| Role mix | Software Engineering 26%, Solutions & Field 15%, Sales & Partnerships 13%, Research 8% | Most balanced with Anthropic (concentration index 0.13, against 0.22 to 0.25) |
| Tech stack | DevOps and infrastructure 28% of roles (5.4 points below the peer mean); cloud 4%, data engineering 7%, GPU 6%, ML frameworks 1% | Databricks 45% cloud, NVIDIA 70% GPU and HPC |
| Seniority | 59% of titles carry no level word, 30% manager or lead, 7% director or executive (highest) | Title habits differ, so read only the manager and director rows |
| Velocity | Open roles 817 to 876 (+7.2%), 73.8 opened and 57.9 closed a week, new roles 9.08% of open roles a week (high) | Only company whose stock grew. Anthropic -6.9%, Databricks -3.5%, NVIDIA -2.4% (provisional) |
| Role growth (adjusted, 8 vs 8 weeks) | Up: Product & Design +143%, Corporate +113%, Other +98%, Marketing & Comms +88%, Sales & Partnerships +52%, Security +43%. Down: Software Engineering -34%, ML / AI Engineering -25%, Solutions & Field -24%, Hardware -23% | The same split as Task 5: commercial and operational functions growing, technical ones not |

**Strategic gaps for OpenAI.** Below peers on Cloud (4% against 20%), Data Engineering (7% against 25%), GPU & HPC (6% against 26%) and Hardware (7% against 16%). It is above peers in Business & GTM (+5.9 points) and Security (+2.6). OpenAI asks for few named cloud providers (28 roles name the most-mentioned one), so the AWS, GCP and Azure gaps (13 to 16 points) mostly reflect that postings do not list platforms.

## 6. Key patterns

**Similarities.** Six skills are common to all four: Python, machine learning, LLMs, AI agents, observability and distributed systems. OpenAI and Anthropic are near twins in skill categories (cosine 0.965) and in the shape of their hiring mix.

**Differences.**
- **Anthropic** leans to research and safety: AI safety 11% (6.3x the others), reinforcement learning, evals, MCP. It has the highest ML and AI concept share (57%) and Security 16%.
- **Databricks** is a platform and sales business: Cloud 45%, Data Engineering 57%, Solutions & Field 41% of roles, all three clouds named in 39 to 44% of roles.
- **NVIDIA** is silicon and systems: GPU & HPC 70%, Hardware 45%, C++ and CUDA. Sales is only 4% of its roles.

**Velocity.** On the unbiased flows OpenAI is the only company growing its open stock and it has the highest new-role rate; Anthropic has the biggest net shrink of the three companies with full flows (about -13 roles a week). Databricks' new-role rate (4.23% of open roles a week) is now the lowest, so its bucket is low. Adjusted posting-date growth is -35.4% for Anthropic and -33.1% for Databricks; Anthropic's weekly churn is now 7.2%, under the 9% cut-off, so its figure is no longer marked low confidence.

**White space.** Databases, ML Frameworks and Web & APIs are at or below 10% of roles at all four companies, mostly because postings rarely name them. No skill now meets the "growing at all four" rule (recent share at least 1.2x the older share, with at least 10 recent postings). Go-to-market still rises at all four (x1.12 to x3.45, strongest at NVIDIA from a low base) but misses the cut-off at Anthropic (x1.12). No role category grows at all four.

## 7. Limitations

- **Mentioned is not required.** Shares count any mention of a skill (Task 4), so thin categories may be under-reported rather than absent.
- **Small cells.** The OpenAI cloud mix rests on 28 roles at most; role-growth percentages on a base of one or two roles a week swing widely. Read sign and rank.
- **NVIDIA flows are provisional.** One 12-day interval (4 to 16 Nov). Its posting-date growth also carries the bulk-repost handling described in Task 5.
- **Seniority is title-based.** "Mid" means no level word. Anthropic and OpenAI rarely write "Senior", so senior-level shares across companies are not comparable and are not interpreted.
- **Per-posting shares.** NVIDIA (181 open postings in duplicate groups) and Databricks (151) post the same role in several cities, which slightly inflates their shares against OpenAI (61) and Anthropic (25).
- **Rule-based role categories** (Task 4); about 9% of OpenAI's roles are "Other".
- **Gap thresholds are judgement.** The 2x, 0.5x, 5% and 10% cut-offs are fixed round numbers, so the lists change at the margin if they move.
- **Four companies only.** "Peers" means the other three of the set, not the market.

## 8. Update, 30 November snapshot

This report was written on the 23 Nov snapshot. The 26 and 30 Nov snapshots (OpenAI, Anthropic, Databricks; NVIDIA still not collected) moved these figures. The method is unchanged.

| Figure | 23 Nov | 30 Nov | Why |
|---|---|---|---|
| OpenAI open roles, change since 4 Nov | 852, +4.3% | 876, +7.2% | Openings kept exceeding closures |
| OpenAI opened / closed per week | 82.5 / 69.6 | 73.8 / 57.9 | Longer flow window (26 days) |
| Databricks velocity bucket | medium | **low** | New-role rate 4.23% of open roles a week, under the 5% cut-off |
| Databricks adjusted growth | -2.7% | -33.1% | Window slid to the weeks of 2 to 23 Nov; the week of 23 Nov is low at three companies |
| Anthropic growth confidence | low | normal | Weekly churn 7.2% of open roles, under the 9% cut-off |
| OpenAI distinctive skills | 3 | 2 | Evals fell under 2x the other three's mean |
| Skill growing at all four | Go-to-market | none | Anthropic's ratio x1.12 is under the 1.2 cut-off |

**Findings that changed.** Two findings no longer hold as stated: Go-to-market is no longer a white-space skill growing at all four companies (it still rises at all four, but not by the rule's margin at Anthropic), and Databricks moves from medium to low hiring velocity. The rest stand: OpenAI is still the only company growing its open stock, with the highest new-role rate; Anthropic is still its closest peer on every view; the gaps, distinctive lanes and thin categories are the same apart from evals at OpenAI.
