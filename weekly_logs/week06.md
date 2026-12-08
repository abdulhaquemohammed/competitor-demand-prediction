# Week 6 (w/c 7 Dec 2026)

**Roles this week:** all four (individual track): Scrum Leader, Data Quality Lead, Documentation Lead, Technical Lead.

## Progress
- Checked Anthropic's 30 Nov snapshot, which showed no change from 26 Nov. It was a live collection, not cached data: the same 634 roles stayed open over the US holiday weekend, but 7 records carried new `updated_at` times and one description changed.
- Added `src/snapshot_check.py`. After every collection it compares each company's snapshot with its previous one and writes `docs/snapshot_checks.csv`. An identical snapshot is flagged as stale, fails the run and is left out of `trends.py`. No past snapshot was identical.
- `trends.py` now counts a week as complete only up to each company's last good snapshot, not its last attempted one.
- Investigated NVIDIA's HTTP 429s. The likely cause is our earlier volume from one IP (about 2,900 requests on 4 Nov, about 400 on 16 Nov, at one a second). The site now sends a bot-check page with no Retry-After header, even for robots.txt. The 16 Nov run had also treated a 429 on robots.txt as "no restrictions" and carried on; that is fixed. The collector now waits at least 5 seconds between NVIDIA requests, honours Retry-After, retries a 429 at most once after a 10-minute wait, and otherwise stops.
- Ran the 8 Dec snapshot. OpenAI, Anthropic and Databricks were collected. NVIDIA still returned 429 after the one retry, so it stopped as designed and was not collected.
- Reran the chain (build, preprocess, skills, trends, compare, forecast, similarity) and refreshed Tasks 4 to 8 and notebooks 04 to 08 to the 8 Dec snapshot.

## Findings
- The week of 23 Nov is still low with complete data (OpenAI 49, Anthropic 10, Databricks 21 unique new roles), and the week of 30 Nov rebounds (81, 69, 32). The drop was real and limited to one week.
- Task 7: OpenAI and Anthropic now use the 4-week moving average (94.0 and 44.4 a week); Databricks stays naive (33.3); NVIDIA damped Holt (182.1 at step 1). All four forecasts are within 27% of the snapshot inflow again.
- Task 6: Anthropic's open stock is flat (-0.1%); Databricks now has the biggest net shrink. The compare.py check that open-role category shares stay within 3 points of Task 4's all-postings shares failed for one cell (OpenAI DevOps & Infrastructure, 3.6 points). The outputs are written; the tolerance is left unchanged pending a decision.
- Task 8: the main findings hold. The chosen cluster count fell from 9 to 8, and NVIDIA edged ahead of Databricks as OpenAI's second closest on tech stack (not separated).

## Blockers
- NVIDIA's careers site blocks the collector (HTTP 429 bot check). Its data stay at 16 Nov.

## Next steps
- Start Task 9.
- Decide what to do about NVIDIA: ask for permission or a data export, or keep it at 16 Nov and say so.
- Decide whether the Task 6 category check needs a wider tolerance or a different comparison base.
