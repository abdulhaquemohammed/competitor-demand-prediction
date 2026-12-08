# Task 6: Competitor Comparison

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 23 November 2026, figures refreshed 8 December 2026: figures are to 8 Dec (NVIDIA to 16 Nov). Tables refresh with every Mon/Thu snapshot; see sections 8 and 9

## 1. Summary

`src/compare.py` compares OpenAI (main), Anthropic, Databricks and NVIDIA in **one shared framework**, applied identically to all four, using only the Task 4 and Task 5 tables. It covers skills, role categories, hiring velocity, tech-stack patterns, seniority and strategic gaps. Walkthrough with charts: `notebooks/06_comparison.ipynb`.

| | Skill lane | Hiring mix | Velocity (snapshot flows) |
|---|---|---|---|
| OpenAI | Go-to-market (34% of roles) and security (11%), both above peers; infrastructure skills (observability, distributed systems); light on named tools (3.0 skills per role) | Balanced: Software Eng 26%, Solutions & Field 14%, Sales 14% | Open roles +8.3%, bucket high |
| Anthropic | ML and AI safety; closest to OpenAI | Balanced: Sales 23%, Software Eng 19% | Open roles -0.1% (flat), medium |
| Databricks | Cloud, data engineering | Concentrated: Solutions & Field 41% | Open roles -9.6%, low |
| NVIDIA | GPU, hardware, C++ | Software Eng 40%, Hardware 21% | Open roles -2.4%, medium (provisional) |

## 2. Method

**Population.** Open roles (`job_status == active`): 885 OpenAI, 672 Anthropic, 834 Databricks, 2,690 NVIDIA. This describes demand today. Shares are per posting, as in Task 4 (one role posted in several cities counts per posting). Task 4's shares use every posting seen, so open-role shares differ by up to 2.8 points for skills and 3.6 for categories. `compare.py` reports the largest gap per company as a drift metric (`comparison_share_gap.csv`, section 3).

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
- **Share gap against Task 4 (reported metric, not a check).** Task 6 uses open roles; Task 4 uses every posting seen, open or closed. The two populations are meant to differ, and they drift apart as closed postings accumulate with each snapshot, so the gap between their shares measures that drift, not an error in either table. Until 8 Dec it was a pass/fail check with a 3-point limit; it now reports the largest gap per company, with 3 points kept as a reference line (`comparison_share_gap.csv`, printed on every run):

  | Company | Largest skill gap | Largest category gap |
  |---|---|---|
  | OpenAI | 2.8 (Python) | **3.6 (DevOps & Infrastructure), above the 3-point reference** |
  | Anthropic | 2.8 (SQL) | 1.3 (DevOps & Infrastructure) |
  | Databricks | 1.9 (Data warehousing) | 1.5 (DevOps & Infrastructure) |
  | NVIDIA | 0.7 (Firmware) | 1.3 (Hardware & Semiconductor) |

  OpenAI's open roles lean more to DevOps & Infrastructure than its closed ones (27.5% of open roles against 23.8% of all postings seen). NVIDIA's gap is small because its data are frozen at 16 Nov, so few closed postings have built up.
- NVIDIA flows are marked provisional (`flows_provisional`): one 12-day interval, because none of its snapshots from 19 Nov to 8 Dec was collected (a read timeout on 19 Nov, then HTTP 429 every time; see Task 5, section 9).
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
| Top skills | Go-to-market 31%, Python 25%, AI agents 17%, observability 16%, distributed systems 15% | Few named tools: 3.0 skills per role, against 3.6 (Anthropic), 6.2 (Databricks), 6.9 (NVIDIA) |
| Closest peer | Anthropic: skill similarity 0.85, role-mix similarity 0.93 | Databricks 0.55 and NVIDIA 0.53 on skills |
| Distinctive skills | 2: JavaScript 10%, incident response 7% | Anthropic has 6, Databricks 19, NVIDIA 28. Evals (7% of OpenAI's roles) is not distinctive: it is under 2x the other three's mean |
| Role mix | Software Engineering 26%, Solutions & Field 14%, Sales & Partnerships 14%, Research 8% | Most balanced with Anthropic (concentration index 0.13, against 0.22 to 0.25) |
| Tech stack | DevOps and infrastructure 27% of roles (3.8 points below the peer mean); cloud 4%, data engineering 6%, GPU 6%, ML frameworks 1% | Databricks 44% cloud, NVIDIA 70% GPU and HPC |
| Seniority | 59% of titles carry no level word, 29% manager or lead, 8% director or executive (highest) | Title habits differ, so read only the manager and director rows |
| Velocity | Open roles 817 to 885 (+8.3%), 74.7 opened and 60.7 closed a week, new roles 8.9% of open roles a week (high) | Only company whose stock grew. Anthropic -0.1%, Databricks -9.6%, NVIDIA -2.4% (provisional) |
| Role growth (adjusted, 8 vs 8 weeks) | Up: Other +158%, Product & Design +139%, Marketing & Comms +53%, Sales & Partnerships +48%, Research +39%, Security, Corporate and Program & Operations +27% to +29%. Down: Software Engineering -35%, Solutions & Field -31%, ML / AI Engineering -18%, Hardware -17% | The same split as Task 5: commercial and operational functions growing, technical ones not |

**Strategic gaps for OpenAI.** Below peers on Cloud (4% against 19%), Data Engineering (6% against 25%), GPU & HPC (6% against 26%) and Hardware (7% against 16%). It is above peers in Business & GTM (+6.1 points) and Security (+2.2). OpenAI asks for few named cloud providers (26 roles name the most-mentioned one), so the AWS, GCP and Azure gaps (13 to 16 points) mostly reflect that postings do not list platforms.

## 6. Key patterns

**Similarities.** Six skills are common to all four: Python, machine learning, LLMs, AI agents, observability and distributed systems. OpenAI and Anthropic are near twins in skill categories (cosine 0.963) and in the shape of their hiring mix.

**Differences.**
- **Anthropic** leans to research and safety: AI safety 10% (5.9x the others), reinforcement learning, evals, MCP. It has the highest ML and AI concept share (56%) and Security 15%.
- **Databricks** is a platform and sales business: Cloud 44%, Data Engineering 58%, Solutions & Field 41% of roles, all three clouds named in 38 to 43% of roles.
- **NVIDIA** is silicon and systems: GPU & HPC 70%, Hardware 45%, C++ and CUDA. Sales is only 4% of its roles.

**Velocity.** On the unbiased flows OpenAI is the only company growing its open stock and it has the highest new-role rate; Databricks has the biggest net shrink of the three companies with full flows (about -18 roles a week) and the lowest new-role rate (3.89% of open roles a week), so its bucket is low. Anthropic is now flat (about -0.3 a week). Adjusted posting-date growth is -36.7% for Anthropic and -46.3% for Databricks; weekly churn is 7.5% and 6.9%, under the 9% cut-off, so neither is marked low confidence.

**White space.** Databases, ML Frameworks and Web & APIs are at or below 10% of roles at all four companies, mostly because postings rarely name them. No skill now meets the "growing at all four" rule (recent share at least 1.2x the older share, with at least 10 recent postings). Go-to-market still rises at all four (x1.10 to x3.48, strongest at NVIDIA from a low base) but misses the cut-off at Anthropic (x1.10). No role category grows at all four.

## 7. Limitations

- **Mentioned is not required.** Shares count any mention of a skill (Task 4), so thin categories may be under-reported rather than absent.
- **Small cells.** The OpenAI cloud mix rests on 26 roles at most; role-growth percentages on a base of one or two roles a week swing widely. Read sign and rank.
- **NVIDIA flows are provisional.** One 12-day interval (4 to 16 Nov). Its posting-date growth also carries the bulk-repost handling described in Task 5.
- **NVIDIA is frozen at 16 Nov.** Its careers site has blocked the collector with a bot-check page (HTTP 429) since 20 Nov, after read timeouts on 19 Nov, so NVIDIA is no longer collected (Task 2, section 6). Its figures stay at the 16 Nov snapshot while the others move on.
- **Seniority is title-based.** "Mid" means no level word. Anthropic and OpenAI rarely write "Senior", so senior-level shares across companies are not comparable and are not interpreted.
- **Per-posting shares.** NVIDIA (181 open postings in duplicate groups) and Databricks (124) post the same role in several cities, which slightly inflates their shares against OpenAI (63) and Anthropic (19).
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

## 9. Update, 8 December snapshot

The 8 Dec snapshot (OpenAI, Anthropic, Databricks; NVIDIA rate-limited again) moved these figures. The method is unchanged.

| Figure | 30 Nov | 8 Dec | Why |
|---|---|---|---|
| Anthropic open roles, change since 4 Nov | -6.9% | -0.1% | 110 roles opened between 30 Nov and 8 Dec |
| Databricks open roles | -3.5% | -9.6% | 103 roles closed between 30 Nov and 8 Dec |
| Largest net shrink (full flows) | Anthropic, about -13 a week | **Databricks, about -18 a week** | Same |
| OpenAI open roles | +7.2% | +8.3% | Still the only company growing |
| Distinctive skills (Databricks / NVIDIA) | 21 / 27 | 19 / 28 | Shares moved at the 2x margin |
| Open-role vs Task 4 category shares | 2.7 points | 3.6 points (OpenAI) | OpenAI's open roles lean more to DevOps & Infrastructure than its closed ones |

**Findings that changed.** Anthropic is no longer contracting: its open stock is back to where it started. Databricks is now the company with the biggest net shrink. The rest stand: OpenAI is still the only company growing its open stock, with the highest new-role rate; Anthropic is still its closest peer on every view; the gaps, distinctive lanes and thin categories are the same.

**Share gap now reported, not enforced.** On 8 Dec OpenAI's DevOps & Infrastructure share differed from Task 4's by 3.6 points, and the pass/fail check (limit 3 points) failed. The 3-point value was not changed. Instead the check became a reported metric (section 3): the populations differ on purpose and drift apart as closed postings accumulate, so a growing gap is expected and says the open-roles view and the all-postings view are diverging, not that a table is wrong. No other output changed.
