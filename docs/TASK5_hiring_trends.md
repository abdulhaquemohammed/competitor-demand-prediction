# Task 5: Hiring Trend Analysis

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 20 November 2026, figures refreshed 8 December 2026: figures are to 8 Dec (NVIDIA to 16 Nov). Tables refresh with every Mon/Thu snapshot; see sections 7 to 9

## 1. Summary

`src/trends.py` aggregates new postings by week and month, measures hiring velocity from snapshot to snapshot, and flags growth, decline and spikes. Walkthrough with charts: `notebooks/05_trends.ipynb`.

Two series, with opposite weaknesses:

| Series | Source | Strength | Weakness |
|---|---|---|---|
| Posting-date (weekly, monthly) | `posting_date` of open roles | Long: 26 weeks | Biased: closed roles are missing, so older weeks look emptier. Raw counts look like acceleration even when hiring is flat |
| Snapshot flows | Which jobs were open at each snapshot | Unbiased: we watch jobs open and close | Short: since 4 Nov 2026 (34 days, NVIDIA 12) |

Two data problems were fixed first: missed snapshots (Task 2 report, item 8) and NVIDIA's bulk-repost dates (section 3). Where the two series disagree, trust the snapshot flows.

## 2. Method

| Decision | Choice | Why |
|---|---|---|
| Unit | Unique role: identical `description_hash` within company and week counts once. Raw count kept in `new_postings_raw` | One role posted in ten cities is one hiring decision |
| Window | Last 26 complete weeks (8 Jun to 30 Nov 2026). A week is complete for a company only if its last good snapshot is after that week's Sunday (a failed collection writes no snapshot, and a snapshot identical to the previous one is flagged stale and left out; `docs/snapshot_checks.csv`), so NVIDIA (latest snapshot 16 Nov) stops at the week of 9 Nov and its later weeks are blank. Current incomplete week and month dropped | A partial week looks like a decline |
| Survivorship correction | Weekly closure rate by posting-age band (0-7, 7-14, 14-30, 30-60, 60-90, 90-180, 180+ days) from jobs open at the first snapshot (4 Nov) that closed by the latest. Bands with under 30 jobs use the company-wide rate. `S(age) = exp(-cumulative closure rate)`; adjusted = observed / S(age), factor capped at 3 | Estimates how many roles were posted, not how many survive |
| Spikes | A week is flagged `spike` or `decline` if the adjusted count is outside median +/- 3 x MAD of the previous 8 weeks (at least 4 weeks of history, MAD floor 3) | Robust to one-off weeks; tested on the adjusted series because the raw series ramps up by survivorship alone |
| Snapshot flows | `opened` = in this snapshot but not the previous one, `closed` = the reverse. Real snapshot dates; the baseline is excluded from `opened`; failed snapshots are skipped | A missed snapshot would otherwise show as a mass closure |
| Velocity bucket (company) | New unique roles per week over the last 4 weeks as a share of open roles: low under 5%, medium 5-7%, high 7% or more | Size-neutral. Cut-offs are fixed round numbers set after seeing the four values (range 3.9% to 8.9% at 8 Dec), so treat the labels as relative |
| Velocity bucket (role) | Terciles of adjusted growth across all company x category pairs. Pairs with under 10 unique roles in the 16-week window or no roles in the earlier 8 weeks are `insufficient data` | Tiny categories cannot be "high growth" |
| Seasonality | Day-of-week only | See limitations |

**Shared time-series structure.** `weekly_postings.csv` and `monthly_postings.csv` are one row per `company_name` + `week_start` (ISO Monday) or `month_start`, with metrics as columns, and the same weeks for every company. Task 7 forecasting can read them directly.

## 3. Validation

**NVIDIA bulk reposts.** 1,351 NVIDIA postings (45%) carried the date 30 Oct, a fake spike in 2026-W44. Their requisition numbers are old (median JR2022589, against JR2027456 for other October roles), so Workday reset `startDate` in a bulk repost. `build_dataset.py` finds candidate days for any company by count (at least 50 postings and 10 times the company's median daily count). For companies with numeric requisition IDs a candidate is only a bulk-repost day if its median requisition number is below the 25th percentile of requisition numbers on non-candidate days within 14 days either side. A genuinely busy day has new requisitions; a repost does not. Companies without numeric IDs use the count rule alone.

| Candidate day (NVIDIA) | Postings | Median req | 25th percentile nearby | Bulk repost? |
|---|---|---|---|---|
| 30 Oct | 1,351 | JR2022589 | JR2024595 | yes |
| 31 Oct | 64 | JR2024465 | JR2024758 | yes |
| 2 Nov | 100 | JR2028307 | JR2024849 | no, genuine new roles |
| 3 Nov | 67 | JR2027828 | JR2024942 | no, genuine new roles |

No other company has a candidate day. Full table: `docs/bulk_repost_candidates.csv`. The 31 Oct margin is thin (JR2024465 against JR2024758).

| Route | Result |
|---|---|
| Impute dates from requisition number (rolling median of date by requisition number, then interpolate) | 5-fold held-out MAE on normal NVIDIA postings: **37.0 days**. Spearman 0.70 |
| Rule | Impute only if MAE is 30 days or less |
| **Route taken** | **Fallback.** Dates kept, `posting_date_source = "bulk_repost"`, original in `posting_date_raw`. These 1,415 postings are left out of new-posting counts and the date-based Task 4 tables, and kept in open-stock counts |

Requisition numbers rise with time but too loosely to date a role within a month, so imputing would invent precision. Detail per company: `docs/posting_date_fix.csv`.

**Cross-check: adjusted posting-date series vs snapshot inflow.** The survivorship-adjusted new roles per week (each company's latest 2 complete weeks: 23 and 30 Nov, NVIDIA 2 and 9 Nov) should roughly match the unbiased inflow from the snapshots (`opened_per_week`, 4 Nov to 8 Dec; NVIDIA 4 to 16 Nov).

| Company | Adjusted new roles/week | Snapshot opened/week | Ratio |
|---|---|---|---|
| OpenAI | 70.8 | 74.7 | 0.95 |
| Anthropic | 41.8 | 50.6 | 0.83 |
| Databricks | 27.9 | 45.7 | 0.61 |
| NVIDIA | 274.8 | 145.8 | 1.89 |

Agreement means the survival correction is about right for the recent weeks. For OpenAI and Anthropic the two views are within 17%; Databricks' adjusted figure is 39% below its inflow, partly because the week of 23 Nov is low (section 9). The adjusted series is usable as direction, not as a level. OpenAI's ratio moved from 1.13 on 20 Nov to 1.27 on 23 Nov, 1.11 on 30 Nov and 0.95 on 8 Dec, which shows how unstable the adjusted figure is. NVIDIA disagrees by 89%, mainly because the week of 2 Nov holds 274 unique roles, including the busy days of 2 and 3 Nov (167 postings). NVIDIA's snapshot interval is also a single 12-day one, so I do not trust either figure yet. The snapshot count is postings, not unique roles, so the comparison is approximate.

**Task 4 check.** No skill share for OpenAI, Anthropic or Databricks moved by 3 points or more because of this fix; see the dated note in `docs/TASK4_skill_extraction.md`.

**Sanity checks (all pass on every run of `trends.py`):** weekly and monthly raw sums equal the postings in the window; adjusted is at least unique, and unique is at most raw; no posting date after the latest snapshot; the same 26 weeks for all four companies; no incomplete week for any company (judged by its own latest snapshot); no bulk-repost row in new-posting counts.

## 4. Outputs (`data/processed/`, all committed: no description text)

| File | What | Used in |
|---|---|---|
| `weekly_postings.csv` | Per company and week: `new_postings_raw`, `new_roles_unique`, `new_roles_adjusted`, `rolling_4w`, `wow_change_pct`, `spike_flag`. Weeks a company's snapshots do not yet cover are blank | Tasks 7, 9 |
| `monthly_postings.csv` | Same per complete month, 5 months (July to November). `rolling_3m`, `mom_change_pct`; `spike_flag` empty (too few months) | Task 7 |
| `snapshot_flows.csv` | Per company and snapshot interval: `open_postings`, `opened`, `closed`, `net_change`, `days`, per week | Tasks 7, 9 |
| `velocity_summary.csv` | Per company: last 4 vs previous 4 weeks, growth (raw and adjusted), flows, open-stock change, bucket | Tasks 6, 9 |
| `role_velocity.csv` | Company x role category: last 8 vs previous 8 weeks, growth, bucket | Tasks 6, 9 |
| `posting_weekday.csv` | Share of postings by weekday per company | Task 9 |

## 5. Key hiring patterns

Lead with the snapshot flows (unbiased, 4 Nov to 8 Dec; NVIDIA 4 to 16 Nov, because none of its snapshots from 19 Nov was collected). Adjusted posting-date growth is second and moves a lot between snapshots (section 6). NVIDIA flow figures are **provisional**: one 12-day interval.

| Company | Open roles, change | Opened / closed per week | Adjusted new-role growth, last 4 vs previous 4 weeks | New roles/week (last 4) | Bucket |
|---|---|---|---|---|---|
| OpenAI | 817 to 885 (+8.3%) | 74.7 / 60.7 | +13.2% | 78.8 | high |
| Anthropic | 681 to 680 (-0.1%) | 50.6 / 50.9 | -36.7% | 38.8 | medium |
| Databricks | 925 to 836 (-9.6%) | 45.7 / 64.0 | -46.3% | 32.5 | low |
| NVIDIA (provisional) | 2,755 to 2,690 (-2.4%) | 145.8 / 183.8 | +93.4% (driven by the week of 2 Nov) | 149.5 | medium |

**OpenAI (main company).**
- Flows first: the only company whose open stock grew (+8.3%). It opened about 75 roles a week and closed about 61, and its new-role rate, 8.9% of open roles per week, is the highest of the four.
- Raw new roles rose 45% (54.5 to 78.8 a week); adjusted growth is +13.2%. That figure was +3.0% on 20 Nov and +32.7% on 30 Nov, so treat it as direction only. The flow, more opened than closed, is the headline.
- By role (adjusted, last 8 weeks vs previous 8): fastest growth in Product & Design (3.8 new roles a week, +139%), Marketing & Comms (+53%), Sales & Partnerships (+48%) and Research (+39%); Security, Corporate and Program & Operations are each up about 27% to 29%. Sales & Partnerships (12.1 a week) is the biggest category by new roles. Software Engineering (9.5 a week) is down 35%, Solutions & Field down 31%, ML / AI Engineering down 18% and Hardware down 17%. So OpenAI's recent hiring still leans commercial and operational more than technical, with Research the exception.

**Comparison.**
- **Anthropic** is now flat on the flows: openings (about 51 a week) match closures (about 51), and open stock is 680 against 681 at the start. It shrank through November and then opened 110 roles between 30 Nov and 8 Dec. Its adjusted growth is -36.7%, which compares the last 4 weeks (including the low week of 23 Nov) with the 4 before; read it as direction only. Only Marketing & Comms (+52%) and Research (+11%) grow among categories with enough data.
- **Databricks** is now the clearest contraction: open stock fell 9.6% (closures about 64 a week against about 46 openings; 103 roles closed between 30 Nov and 8 Dec), and adjusted posting-date growth is -46.3%. Its new-role rate (3.9% of open roles a week) is the lowest, so its bucket is low. Growth sits in Sales & Partnerships (13.8 new roles a week, +53%), consistent with the Task 4 sales-skill signals. Software Engineering is down 49%.
- **NVIDIA** (provisional) is the largest hirer by volume. Its open stock fell 2.4% over the 12 days (about 146 opened and 184 closed a week), so the flows show no growth. The posting-date series shows a sharp rise (+93.4% adjusted) that comes from the week of 2 Nov (274 unique roles, flagged as a spike) and is not confirmed by the flows. Role growth is broad: Research (+168%), Product & Design (+206%), Data (+209%, 13 roles), Hardware and Software Engineering (+39% and +41%).
- **Churn is high everywhere**: about 7% of open roles close each week (6.7% to 7.5%, `comparison_velocity.csv`). At that rate a role's median life is roughly two to three months.

**Spikes and declines.** Many flags fall in June to August (Anthropic 6 Jul and 10 to 17 Aug, OpenAI 6 Jul, 20 Jul, 3 Aug and 31 Aug, Databricks 24 Aug, NVIDIA 24 Aug). The correction is capped at 3 before about August, so earlier weeks are a floor and those flags partly reflect that step. Treat flags from September onwards as the reliable ones: Anthropic declines in the weeks of 26 Oct and 9, 16 and 23 Nov; Databricks spikes in the weeks of 5 and 26 Oct; OpenAI spikes in the weeks of 2, 9 and 16 Nov; NVIDIA's week of 2 Nov (274 unique roles). With the week of 30 Nov in the history, the low week of 23 Nov is no longer flagged for OpenAI or Databricks (it is still flagged for Anthropic).

**Day of week.** Monday to Friday takes 96.1% of OpenAI postings, 94.3% of Anthropic, 95.4% of Databricks and 92.4% of NVIDIA, which has the most weekend postings (7.6%).

## 6. Limitations

- **No monthly or annual seasonality.** There is under a year of usable data, and older months are survivors only. Estimating seasonality would mix real seasonal swing with survivorship. Only day-of-week is reported. This needs a year of snapshots or the Kaggle baseline.
- **The survival curve comes from 34 days.** Closure rates of 3 to 9% a week are measured on one short window and assumed constant for older ages. The 3x cap limits the damage, but adjusted figures for weeks before August are floors. Short-term feed flicker (a role closing and reopening) raises measured closure.
- **Adjusted growth is unstable between snapshots.** OpenAI's adjusted growth moved about 30 points in 3 days (+3.0% on 20 Nov, +32.6% on 23 Nov) while its snapshot flows barely changed (stock +4.4% to +4.3%). Databricks' moved about 30 points between 23 and 30 Nov (-2.7% to -33.1%). The correction rests on a short closure window and a sliding 4-week comparison, so snapshot flows stay the headline signal and adjusted growth is direction only.
- **Snapshot flows are short and uneven.** Intervals are 1 to 8 days (NVIDIA 12); per-week rates from 1-day intervals are noisy. NVIDIA has one interval only (4 to 16 Nov), and its weekly rows from 16 Nov are blank because its data does not cover them.
- **NVIDIA is frozen at 16 Nov.** Its careers site has blocked the collector with a bot-check page (HTTP 429) since 20 Nov, after read timeouts on 19 Nov, so NVIDIA is no longer collected (Task 2, section 6). Its figures stay at the 16 Nov snapshot while the others move on.
- **NVIDIA dates.** The two confirmed repost days (30 and 31 Oct, 1,415 postings) are left out of new-posting counts. The 31 Oct decision is close (see the table in section 3). 2 and 3 Nov are kept as genuine, so the week of 2 Nov is very large, and NVIDIA's growth percentages should be read with that in mind. NVIDIA dates are date-only, the others carry a time (UTC).
- **Unique-role collapse** treats identical descriptions as one role. Roles that are reposted with the same text in the same week are also merged.
- **Role categories** are rule-based on titles (Task 4); "Other" is large for OpenAI (95 roles in the window).
- **Small cells.** Role-growth percentages on a base of 1 or 2 roles a week swing widely. Read sign and rank only. 10 of 51 company-category pairs have too little data for a bucket.
- **Velocity buckets are relative.** With four companies the cut-offs are judgement, not statistics.

## 7. Update, 23 November 2026

This report was written on the 20 Nov snapshot. The 23 Nov snapshot (OpenAI, Anthropic, Databricks; NVIDIA not collected) and a window one week further on (last complete week 16 Nov, was 9 Nov) moved these figures:

| Figure | 20 Nov | 23 Nov | Why |
|---|---|---|---|
| OpenAI adjusted new-role growth | +3.0% | +32.6% | Window slid one week (last 4 weeks now 26 Oct to 16 Nov); the latest weeks hold 92 and 99 unique roles. The correction is sensitive to this |
| Anthropic adjusted growth | -29.3% | -34.5% | Same |
| Databricks adjusted growth | -1.4% | -2.7% | Same |
| OpenAI open roles / rate | +4.4%, 8.2% | +4.3%, 9.6% | Snapshot flows barely moved; the new-role rate rose with the busier last weeks |
| Anthropic / Databricks open roles | -6.2% / -3.2% | -6.8% / -3.5% | Two more snapshots |
| OpenAI role growth: Software Engineering / Research | -13% / -41% | -30% / -29% | 8-week windows moved; direction unchanged |
| NVIDIA | stock -2.4%, growth +87.4% | stock -2.4%, growth +88.3% | No new NVIDIA snapshot. Small change from the week-completeness fix below |
| Buckets | high, medium, medium, medium | high, medium, medium, medium | Unchanged |

**Fix made in this update.** NVIDIA's latest snapshot is 16 Nov, but the week of 16 Nov counted as complete for every company. It held only 12 NVIDIA roles, which pulled NVIDIA's last-4-week rate down (bucket "low" at 4.8%) and added a false "decline" flag. `trends.py` now judges completeness per company from its own latest snapshot, so NVIDIA's weeks from 16 Nov are blank and its last 4 weeks are the weeks of 19 Oct to 9 Nov.

## 8. Update, 30 November snapshot

The 26 and 30 Nov snapshots (OpenAI, Anthropic, Databricks; NVIDIA not collected) and a window one week further on (last complete week 23 Nov, was 16 Nov) moved these figures. The method is unchanged.

| Figure | 23 Nov | 30 Nov | Why |
|---|---|---|---|
| OpenAI open roles / new-role rate | +4.3%, 9.6% | +7.2%, 9.1% | 47 roles opened between 23 and 26 Nov |
| Anthropic / Databricks open roles | -6.8% / -3.5% | -6.9% / -3.5% | Two more snapshots |
| Databricks adjusted growth | -2.7% | -33.1% | Window slid one week; the week of 23 Nov holds 20 unique roles |
| Databricks bucket | medium | **low** | New-role rate 4.2% of open roles a week, under the 5% cut-off |
| Anthropic adjusted growth | -34.5% | -35.4% | Same window change |
| OpenAI role growth: Research | -29% | +27% | 8-week windows moved: 4.25 new roles a week, against 2.00 |
| NVIDIA adjusted growth | +88.3% | +91.0% | No new NVIDIA snapshot; the closure rates behind the correction now span 26 days |

**The week of 23 Nov.** New roles drop at OpenAI, Anthropic and Databricks together in the latest complete week (OpenAI 98 to 50 unique roles, Anthropic 39 to 10, Databricks 43 to 20), and all three get a "decline" flag. The week coincides with US Thanksgiving (26 Nov). It is also the first week that depends on the 30 Nov snapshot, and Anthropic's 30 Nov snapshot shows no change from 26 Nov (0 opened, 0 closed; OpenAI 3 and 3), so a quiet or unchanged feed may be part of the drop. Read the latest week with caution until the next snapshots arrive.

**Findings that changed.** Databricks moves from medium to low velocity, and OpenAI's Research hiring turns from falling to rising. The headline stands: OpenAI is the only company growing its open stock, and the snapshot flows remain the main signal.

## 9. Update, 8 December snapshot

The 8 Dec snapshot (OpenAI, Anthropic, Databricks; NVIDIA rate-limited again) and a window one week further on (last complete week 30 Nov, was 23 Nov) moved these figures. One method change: the complete-week rule now uses each company's last *good* snapshot (section 2).

| Figure | 30 Nov | 8 Dec | Why |
|---|---|---|---|
| Anthropic open roles, change since 4 Nov | 634, -6.9% | 680, -0.1% | 110 roles opened between 30 Nov and 8 Dec |
| Databricks open roles | 893, -3.5% | 836, -9.6% | 103 roles closed between 30 Nov and 8 Dec |
| OpenAI open roles | 876, +7.2% | 885, +8.3% | Openings kept exceeding closures |
| OpenAI adjusted growth | +32.7% | +13.2% | Window slid one week |
| Databricks adjusted growth | -33.1% | -46.3% | Same |
| Week of 23 Nov, unique roles (OpenAI / Anthropic / Databricks) | 50 / 10 / 20 | 49 / 10 / 21 | Unchanged: a later snapshot adds almost nothing to a past week |
| Week of 30 Nov, unique roles | not complete | 81 / 69 / 32 | First complete |

**Anthropic's 30 Nov snapshot was live, not stale.** It held the same 634 jobs as on 26 Nov (none opened or closed), but it was not a cached copy: 7 postings carried `updated_at` times from 28 and 29 Nov that were not in the 26 Nov file, and one description changed. The feed answered normally; nothing opened or closed over the holiday weekend. `src/snapshot_check.py` now compares every snapshot with the previous one and writes `docs/snapshot_checks.csv`. A snapshot with the same jobs and identical fields is flagged as stale, the collection run exits non-zero, and `trends.py` leaves it out of week completeness, flows and survival curves. No snapshot so far is identical; Anthropic's 30 Nov one is flagged `unchanged_set` (same jobs, records updated) and kept.

**The week of 23 Nov, with full data.** It stays low at all three companies once its data is complete (table above), and the week after rebounds. The drop is therefore real and limited to that week, which coincides with US Thanksgiving (26 Nov). It is not an artefact of a stale snapshot. These data cannot show that the holiday caused it.

**NVIDIA is still not collected (rate-limited).** Every NVIDIA request now gets an HTTP 429 from Cloudflare, a "Security Check: enable JavaScript and cookies" page with no Retry-After header, starting with robots.txt itself. The likely cause is the volume of earlier runs from one address: about 2,900 requests on 4 Nov (every detail page) and about 400 on 16 Nov, at one request a second. The 16 Nov run also read a 429 on robots.txt as "no robots.txt" and carried on; that was a bug. `collect.py` now spaces Workday requests 5 seconds apart, treats a 429 on robots.txt as a stop, waits for Retry-After (or 10 minutes) and retries once per run. On 8 Dec it waited 10 minutes after the robots.txt 429, retried, and was refused again, so it stopped. Nothing tries to get past the check. NVIDIA figures stay at 16 Nov until the block lifts.

**Findings that changed.** Anthropic is no longer contracting on the flows (it is flat), and Databricks is now the clearest contraction. OpenAI is still the only company growing its open stock, with the highest new-role rate.
