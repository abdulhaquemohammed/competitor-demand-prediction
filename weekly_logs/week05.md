# Week 5 (w/c 30 Nov 2026)

**Roles this week:** all four (individual track): Scrum Leader, Data Quality Lead, Documentation Lead, Technical Lead.

## Progress
- Completed Task 8: company similarity scoring for OpenAI, Anthropic, Databricks and NVIDIA (`src/similarity.py`). Six views, all scored the same way with 95% bootstrap intervals: skills, role categories, tech-stack tags, weekly hiring trends, TF-IDF of the description text and sentence embeddings (all-MiniLM-L6-v2, chunked and mean-pooled), plus a combined score (headline: unweighted mean of the five non-trend views; the six-view mean is kept as a secondary score). Extra analyses: role-matched similarity (mix effect against content effect), cross-company nearest neighbours, within against between similarity, and KMeans role clusters with a `role_cluster_id` per job. Eleven output tables, three audit tables, notebook and report.
- Reran `compare.py` on the 26 and 30 Nov snapshots so the Task 6 tables match the data Task 8 uses; the skills and role views reproduce Task 6 within 0.001.
- Refreshed Tasks 4 to 7 to the 30 Nov snapshot (trends, compare, forecast, similarity rerun in order; methods unchanged). Databricks' velocity bucket fell from medium to low; Go-to-market no longer meets the "growing at all four" rule; the Task 7 one-SE rule now picks naive for OpenAI and Databricks, so three forecasts repeat the low week of 23 Nov.
- Snapshots continued Mon/Thu for OpenAI, Anthropic and Databricks. NVIDIA still not collected after 16 Nov. Anthropic's 30 Nov snapshot shows no change from 26 Nov.

## Decisions
- Text views use one row per unique description, so a role posted in several cities counts once; structured views stay per posting to match Task 6.
- Company and product names are masked before TF-IDF and embeddings. Technical skills that other employers ask for are kept, even where one company created them (CUDA, Spark, Delta Lake, MLflow, TensorRT, Triton, NVLink, InfiniBand).
- Reworded template text (pay, office policy, mission lines) is removed for the text views only, after checking it loses under 2% of each company's skill mentions.
- Text similarity is the centroid cosine with self-pairs left out of the centroid lengths: the plain version shrinks with sample size and its bootstrap intervals missed the point estimate. The plain values are kept in the outputs.
- The trends view uses week-on-week changes, not levels, and is reported as weak evidence: every interval includes zero. It is left out of the headline combined score because on its own it reorders OpenAI's second-closest peer. It is also reported with the week of 23 Nov left out (a sharp drop at three companies that coincides with US Thanksgiving).
- TF-IDF drops English stop words. "it" in the postings is mostly the pronoun; uppercase "IT" (the department) is kept as its own token.
- Clusters are reported as a rough grouping only: the silhouette is low for every k.

## Blockers
- NVIDIA's snapshots have failed since 16 Nov, so its data lags the other three by two weeks.

## Next steps
- Start Task 9.
- Decide how to handle the NVIDIA failures.
- Rerun `compare.py` and then `similarity.py` after each snapshot update; check whether OpenAI's second-closest peer settles.
