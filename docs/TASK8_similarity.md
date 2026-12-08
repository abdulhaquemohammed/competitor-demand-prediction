# Task 8: Company Similarity Scoring

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 8 December 2026 (snapshots to 30 Nov; NVIDIA to 16 Nov. Rerun `python src/compare.py` and then `python src/similarity.py` after new snapshots)

## 1. Summary

`src/similarity.py` scores how similar OpenAI (main), Anthropic, Databricks and NVIDIA are, in **one shared framework** applied identically to all four: six views, each a 4x4 matrix with a 95% bootstrap interval on every score. The headline combined score is the unweighted mean of the five non-trend views; the six-view mean, which adds trends, is kept as a secondary score. Walkthrough with heatmaps, network graph, UMAP map and clusters: `notebooks/08_similarity.ipynb`.

Task 6 already gave one cosine per pair on share vectors; its skills and role numbers are reproduced here as a check. Task 8 adds the description text itself (TF-IDF and sentence embeddings, with company and product names masked), weekly hiring trends, uncertainty on every score, role-matched similarity (mix effect against content effect), nearest neighbours, within against between similarity, and role clusters.

| Pair | Skills | Role mix | Tech stack | Trends | TF-IDF | Embeddings | Combined (five views) | Combined (six views) |
|---|---|---|---|---|---|---|---|---|
| OpenAI / Anthropic | **0.85** | **0.94** | **0.86** | **0.41** | **0.81** | **0.98** | **0.89** | **0.81** |
| OpenAI / Databricks | 0.55 | 0.80 | 0.58 | -0.18 | 0.62 | 0.95 | 0.70 | 0.55 |
| OpenAI / NVIDIA | 0.53 | 0.83 | 0.57 | 0.04 | 0.61 | 0.88 | 0.68 | 0.58 |
| Anthropic / Databricks | 0.60 | 0.73 | 0.74 | -0.15 | 0.65 | 0.95 | 0.73 | 0.59 |
| Anthropic / NVIDIA | 0.51 | 0.68 | 0.55 | -0.05 | 0.60 | 0.87 | 0.64 | 0.53 |
| Databricks / NVIDIA | 0.33 | 0.54 | 0.30 | 0.21 | 0.52 | 0.87 | 0.51 | 0.46 |

(`similarity_combined.csv`; intervals in `similarity_scores.csv`.)

**Main findings.**
- **OpenAI's closest peer is Anthropic in all six views,** and clearly separated from the second closest (intervals do not overlap) in every view except trends.
- **OpenAI's second closest is not settled.** On the headline five-view score it is Databricks (0.70 against NVIDIA's 0.68); on the six-view score it is NVIDIA (0.58 against Databricks' 0.55). The trends view is what moves it. Both pairs of intervals overlap, so neither order is a finding.
- **NVIDIA's distance is both mix and content.** Equalising role mixes raises every NVIDIA pair (the largest mix effects in the table), but inside Software Engineering and Research NVIDIA is still the least similar company.
- **The trends view is weak evidence.** Every interval includes zero, with or without the week of 23 November (which coincides with US Thanksgiving).

## 2. Method

**Population.** Open roles (`job_status == active`), English (Task 4). The 26 and 30 Nov snapshots changed the counts since Task 6, so these are new (`docs/similarity_population.csv`):

| Company | Open roles | Duplicate rows removed | Unique descriptions |
|---|---|---|---|
| OpenAI | 876 | 33 | 843 |
| Anthropic | 624 | 9 | 615 |
| Databricks | 891 | 96 | 795 |
| NVIDIA | 2,690 | 88 | 2,602 |

The structured views count one row per posting, exactly as Task 6, so they reproduce its numbers. The text views use one row per unique `description_hash`, so a role posted in several cities counts once and does not inflate within-company similarity.

| View | Definition | Source |
|---|---|---|
| Skills | Company mean of the binary skill rows, cosine | `skill_matrix.csv` |
| Role categories | Role-category share vectors, cosine | `job_skills.csv` |
| Tech stack | `tech_stack_tags` share vectors, cosine. Also Jaccard of the tag sets used by at least 5% of open roles (Task 6's threshold) | `job_skills.csv` |
| Trends | Spearman correlation of week-on-week changes in `new_roles_adjusted`, complete weeks only, NVIDIA's flagged spike week of 2 Nov left out. Changes, not levels, because levels mostly reflect company size and the shared survivorship ramp. Also reported with the week of 23 Nov left out (section 6) | `weekly_postings.csv` |
| TF-IDF | Unigrams and bigrams, `min_df` 5, `max_df` 0.5, sublinear tf, fitted on the unique masked open-role text, English stop words removed (below). Centroid cosine | `jobs_clean.csv` |
| Embeddings | `all-MiniLM-L6-v2`, chunked at the token limit and mean-pooled per posting. Centroid cosine | `jobs_clean.csv` |
| Combined (headline) | Unweighted mean of the five non-trend views per pair (skills, role categories, tech stack, TF-IDF, embeddings), with each view's rank | derived |
| Combined (six views) | Unweighted mean of all six views, adding the trends correlation. Secondary | derived |

**Uncertainty.** 95% bias-corrected percentile bootstrap, 1,000 resamples, fixed seed. Postings are resampled within each company; the trends view resamples weeks. The TF-IDF vocabulary and the embedding model are held fixed. Both combined scores average the bootstrap replicates of their views, so they have intervals too. A company's closest peer is "clearly separated" when its interval does not overlap the second closest's.

**Why trends is left out of the headline score (judgement call).** The five cosine views all sit on [0, 1] and measure what the companies hire for. The trends view is a correlation on [-1, 1], measures timing, and every one of its intervals includes zero. Averaged in with equal weight, it adds noise and can change the order of pairs on its own (section 5).

**Centroid cosine with self-pairs excluded (judgement call).** The brief asks for the cosine of company centroid vectors. Computed plainly, each posting's similarity to itself (1.0) counts in its centroid's length, which shrinks the score for smaller samples, and resampling with replacement shrinks it further. The plain version failed the "interval contains the point estimate" check (for OpenAI and Anthropic on TF-IDF every resample fell below the point). The score is therefore the centroid cosine with self-pairs left out of each centroid's length: the mean cosine between the two companies' postings over the root of each company's mean cosine between its own distinct postings. It does not depend on sample size. The plain value is kept in the `plain_centroid_cosine` column; for OpenAI and Anthropic it is 0.79 on TF-IDF against 0.81, and on embeddings 0.98 for both.

**Embeddings.** `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, sentence-transformers 6.3.0, torch 2.15.0, run on MPS (Apple GPU), seeded. The model reads 256 tokens; descriptions have a median of 563 tokens, so **4,688 of the 4,855 postings needed chunking**. Each description is split into windows of 254 tokens (room for the start and end tokens), 13,829 chunks in all; a posting's vector is the mean of its chunk vectors, normalised. Vectors are cached in `data/interim/`, keyed by a hash of model, revision, window and text, so a changed input is re-embedded (`docs/similarity_run_info.csv`).

**Masking.** Each company names itself in most of its own unique open roles (OpenAI 90.9%, Anthropic 88.6%, Databricks 99.6%, NVIDIA 93.9%) and almost never in the others'. Product names follow the same pattern: Claude 57.2% of Anthropic's roles, ChatGPT 23.5% of OpenAI's, Lakehouse 24.4% of Databricks' (`docs/similarity_masking.csv`). Left in, the text views would partly measure who wrote the posting. Every name is replaced in every company's text, with "the company" or "the product" for the embedding model, and dropped from the TF-IDF vocabulary.

| Masked | Kept, and why |
|---|---|
| OpenAI, Anthropic, Databricks, NVIDIA (with possessives and "NVIDIANs") | **CUDA**: a GPU programming skill that OpenAI and Anthropic also ask for. Only the library brand CUDA-X is masked |
| ChatGPT, GPT model names, Codex, Sora, DALL-E | **Spark, Delta Lake, MLflow**: open-source projects used across the industry, although Databricks created them |
| Claude | **TensorRT, Triton**: tools other employers list. Triton is also OpenAI's GPU language |
| Lakehouse, Unity Catalog, Lakebase, Lakeflow, Mosaic AI, Genie, Agent Bricks | **NVLink** (borderline): NVIDIA's own interconnect, but a systems skill rather than a brand mention |
| DGX, HGX, MGX, GeForce, RTX, Quadro, Omniverse, Jetson, Isaac, Cosmos, Hopper, Blackwell, Rubin, Grace Hopper, NIM, BlueField, Spectrum-X, Mellanox, Cumulus, and "NVIDIA DRIVE/Clara/..." | **InfiniBand**: an industry standard |

Borderline entries: *Lakehouse* is also a generic architecture term, but Databricks coined and markets it, so it is masked ("data warehouse" stays). *DGX* and *NIM* are Task 4 skills, but they are products only NVIDIA sells, so they are masked. Ambiguous words (DRIVE, Grace, Clara) are masked only directly after "NVIDIA". Masking every name everywhere also removes a few genuine tool mentions, such as "Databricks" in an Anthropic posting (0.3% of Anthropic's roles); this keeps every company treated the same.

**Stop words.** The TF-IDF vectoriser uses scikit-learn's English stop-word list, plus "need" and "make", which topped the shared-term lists without saying anything about the roles, plus the two mask tokens: 321 words in all (`docs/similarity_run_info.csv`). "go" is taken off the list, because Task 3 keeps it on purpose as the Go language. "it" is treated as a stop word: in these postings it is mostly the pronoun (`docs/similarity_population.csv` counts 404, 1,012, 305 and 664 lowercase or capitalised "it" against 91, 206, 156 and 209 uppercase "IT" for OpenAI, Anthropic, Databricks and NVIDIA). Uppercase "IT", the department, is first turned into the token "itdept", so it is kept. Before this, "it" was Anthropic's top distinctive term because Anthropic's postings use the pronoun more, not because they ask for IT skills. The vocabulary is 53,806 terms (`docs/similarity_run_info.csv`).

**Template text.** After masking, the terms that best identified each company were template text that Task 3's 10% rule had missed because it is reworded: OpenAI's mission line, Anthropic's compensation and qualification headers, Databricks' pay-transparency line, NVIDIA's "most forward-thinking people in the world". For the text views only, sentences on pay, office policy, relocation, visas, location and mission blurbs are dropped, and template headers ("Ways to stand out from the crowd") are cut as phrases. Greenhouse bullet lists carry no punctuation, so in a "sentence" over 300 characters only the part from the template phrase onwards is cut. This removes 3.5% (OpenAI), 5.7% (Anthropic), 5.0% (Databricks) and 5.7% (NVIDIA) of the text, and loses 0.00%, 0.72%, 1.55% and 0.39% of taxonomy skill mentions.

**Extra analyses (text views).**

| Analysis | Definition |
|---|---|
| Role-matched | Embedding similarity within each role category with at least 30 unique open roles at two or more companies. "Other" is reported but not interpreted (it is a catch-all). A mix-standardised score reweights both companies to the same role mix over their shared categories; `mix_effect` is that score minus the unadjusted one |
| Nearest neighbours | For each posting, its 10 nearest postings from the other three companies. Ratio = share of neighbours from a company over that company's share of the pool (1 = chance) |
| Within and between | Mean cosine between distinct postings of one company, and between postings of two companies |
| Role clusters | KMeans on the embeddings, k from 8 to 20 by cosine silhouette, labels from each cluster's top TF-IDF terms, 2D coordinates from UMAP |

## 3. Validation

**Task 6 reproduction.** `compare.py` was rerun on the 30 Nov data first. The skills and role-category cosines match `comparison_similarity.csv` within 0.0004 (the tolerance is 0.001; the difference is Task 6's rounding to three decimals). On the 23 Nov data Task 6 was built on, all of its cosines also reproduce exactly.

**Sanity checks (run and fail loudly on every run of `similarity.py`):** every matrix symmetric with a diagonal of 1; cosine and Jaccard scores in [0, 1], Spearman and combined scores in [-1, 1]; skills and role views within 0.001 of Task 6; no masked name left in the text fed to TF-IDF or the embedding model, and none in the TF-IDF vocabulary; no stop word in any term of `similarity_top_terms.csv`, and "itdept" in the vocabulary; template removal loses under 2% of each company's skill mentions; embedding count equals the de-duplicated posting count (4,855); one row per company and `description_hash`; all four companies in every output table; every bootstrap interval contains its point estimate; no description text and no embedding vectors in any output under `data/processed/` (checked against sampled description sentences, string lengths and column counts).

**Determinism.** `python src/similarity.py --check-determinism` runs the whole analysis twice and fails if any output differs; the two runs were identical. Embeddings on MPS were also identical between two separate runs, and differ from CPU embeddings only far below the four-decimal rounding of the outputs.

**Cache.** After a change to the template patterns, only the postings whose text changed were re-embedded; the rest came from the cache.

## 4. Outputs

| File | What | Used in |
|---|---|---|
| `data/processed/similarity_scores.csv` | Long: `view`, `metric`, `company_a`, `company_b`, `score`, `ci_low`, `ci_high`; `p_value` and `n_weeks` for trends (metric `spearman_weekly_change` for all complete weeks, `spearman_weekly_change_excl_week_2026-11-23` for the sensitivity check); `plain_centroid_cosine` for the text views; plus both combined scores (`combined` = mean of five views, `combined_six` = mean of six) | Tasks 9, 10 |
| `data/processed/similarity_matrices.csv` | The 4x4 matrix of every view and both combined scores, stacked | Task 9 |
| `data/processed/similarity_combined.csv` | Per pair: five-view and six-view combined scores, each view's score and rank | Task 9 |
| `data/processed/similarity_closest_peer.csv` | Per company and view: closest and second-closest peer with intervals, `clearly_separated` | Task 9 |
| `data/processed/similarity_role_matched.csv` | Role category x pair, with intervals; `ALL (mix-standardised)` rows carry `unadjusted_score`, `mix_effect` and coverage | Task 9 |
| `data/processed/similarity_neighbours.csv` | Company x neighbour company: ratio to chance, with intervals | Task 9 |
| `data/processed/similarity_within_between.csv` | Within and between mean cosine, TF-IDF and embeddings, with intervals | Task 9 |
| `data/processed/similarity_top_terms.csv` | Top 15 terms driving each pair's TF-IDF similarity, and each company's top 15 distinctive terms | Task 9 |
| `data/processed/role_clusters.csv` | `job_id`, `company_name`, `role_cluster_id`, `cluster_label`, `x`, `y` (every open posting; the brief's recommended `role_cluster_id`) | Tasks 9, 10 |
| `data/processed/cluster_profile.csv` | Per cluster: size, postings per company and per role category, dominant category, where "Other" lands | Task 9 |
| `data/processed/role_cluster_silhouette.csv` | Silhouette for every k from 8 to 20 | This report |
| `docs/similarity_population.csv`, `docs/similarity_masking.csv`, `docs/similarity_run_info.csv` | Population and text audit (including the "it" counts), mention rates before and after masking, model versions and parameters | This report |

No description text and no embedding vectors are committed; vectors stay in `data/interim/` (git-ignored). `similarity.py` reads Task 6's `comparison_similarity.csv`, so it needs rerunning after `compare.py`; it is not part of `run_snapshot.sh`.

## 5. How OpenAI compares

| View | Anthropic | Databricks | NVIDIA | Closest clearly separated? |
|---|---|---|---|---|
| Skills | 0.85 [0.82, 0.88] | 0.55 [0.53, 0.59] | 0.53 [0.50, 0.56] | Yes |
| Role categories | 0.94 [0.91, 0.97] | 0.80 [0.75, 0.85] | 0.83 [0.80, 0.86] | Yes |
| Tech stack (cosine) | 0.86 [0.84, 0.90] | 0.58 [0.55, 0.62] | 0.57 [0.54, 0.61] | Yes |
| Tech stack (tag-set Jaccard) | 0.35 [0.22, 0.41] | 0.32 [0.23, 0.43] | 0.11 [0.08, 0.18] | |
| Trends | 0.41 [-0.03, 0.74] | -0.18 [-0.56, 0.27] | 0.04 [-0.41, 0.50] | No |
| Trends, week of 23 Nov left out | 0.36 [-0.10, 0.75] | -0.32 [-0.64, 0.07] | 0.04 [-0.42, 0.50] | |
| TF-IDF | 0.81 [0.80, 0.83] | 0.62 [0.60, 0.64] | 0.61 [0.59, 0.62] | Yes |
| Embeddings | 0.98 [0.98, 0.98] | 0.95 [0.94, 0.95] | 0.88 [0.88, 0.89] | Yes |
| **Combined, five views (headline)** | **0.89 [0.88, 0.90]** | **0.70 [0.68, 0.72]** | **0.68 [0.67, 0.70]** | Yes |
| Combined, six views | 0.81 [0.73, 0.87] | 0.55 [0.49, 0.63] | 0.58 [0.50, 0.66] | Yes |

- **Anthropic is OpenAI's twin.** Rank 1 in every view. Equalising role mixes changes their embedding similarity by only 0.0022, because their mixes already match. OpenAI's postings find Anthropic's as nearest neighbours 2.98 times as often as chance, and Anthropic's find OpenAI's 2.96 times as often.
- **Second place depends on the view, and on whether trends is included.** NVIDIA shares OpenAI's engineering mix (role mix 0.83 against Databricks' 0.80); Databricks shares more of its skills and text. On the headline five-view score Databricks is second (0.70 [0.68, 0.72] against NVIDIA's 0.68 [0.67, 0.70]). On the six-view score NVIDIA is second (0.58 [0.50, 0.66] against Databricks' 0.55 [0.49, 0.63]). **The trends view is what moves it:** OpenAI and Databricks correlate at -0.18 on trends and OpenAI and NVIDIA at 0.04, a gap large enough to reverse Databricks' small lead on the other five views. In both versions the two intervals overlap, so OpenAI's second-closest peer is not settled. On the tag-set Jaccard, OpenAI overlaps with Databricks (0.32) nearly as much as with Anthropic (0.35), and the intervals overlap.
- **OpenAI has little hiring voice of its own in meaning.** Its within-company embedding similarity (0.549) is level with its similarity to Databricks (0.550). In TF-IDF its within score (0.046) beats all its between scores, so what is distinctive is specific vocabulary: "judgment", "launch", "ownership", "user".

## 6. Key findings

### Mix effect against content effect

| Pair | Unadjusted | Same role mix | Mix effect | Shared categories |
|---|---|---|---|---|
| OpenAI / Anthropic | 0.98 | 0.98 | 0.0022 | 6 |
| OpenAI / Databricks | 0.95 | 0.94 | -0.0067 | 3 |
| OpenAI / NVIDIA | 0.88 | 0.92 | 0.0361 | 6 |
| Anthropic / Databricks | 0.95 | 0.94 | -0.0047 | 3 |
| Anthropic / NVIDIA | 0.87 | 0.91 | 0.0448 | 6 |
| Databricks / NVIDIA | 0.87 | 0.92 | 0.0527 | 3 |

(Embeddings, `similarity_role_matched.csv`.)

- **NVIDIA: mostly mix, with a content effect left.** The three largest mix effects are the NVIDIA pairs: part of its distance is its hardware-heavy mix. Within the same category it still reads differently in technical roles: Software Engineering with OpenAI 0.91 [0.90, 0.92], against OpenAI and Anthropic 0.98 [0.97, 0.98]; Research with OpenAI 0.82 [0.80, 0.85], against OpenAI and Anthropic 0.97 [0.95, 0.98]. In commercial and operational roles NVIDIA is close to the others (Sales & Partnerships with OpenAI 0.92, Program & Operations 0.94). Its hardware roles match OpenAI's small hardware team well (0.93, on 30 OpenAI roles).
- **Databricks pairs fall slightly when mixes are equalised.** Their shared sales and solutions weight was making them look a little more alike than like-for-like roles are. Their mix-standardised scores rest on three shared categories only (coverage 54% of OpenAI's roles, 51% of Anthropic's).
- **Solutions & Field differs most across companies** among the large categories (OpenAI and NVIDIA 0.88): each company's architects sell a different product.

### Shared and distinctive vocabulary

| | Top terms (TF-IDF) |
|---|---|
| Shared, OpenAI / Anthropic | research, model, customer, scale, security, business, support, operate, infrastructure, capability |
| Shared, OpenAI / Databricks | customer, business, account, strategy, sales, executive, scale, enterprise, decision, value |
| Shared, OpenAI / NVIDIA | model, customer, research, support, performance, improve, infrastructure, production, test, learn |
| Distinctive, OpenAI | judgment, bring, turn, user, research, clear, launch, ambiguous, improve, ownership |
| Distinctive, Anthropic | run, safe, beneficial, end, responsibility, policy, hold, ship, deal, legal |
| Distinctive, Databricks | data ai, customer, account, big data, azure, big, cloud, aws, aws azure, sell |
| Distinctive, NVIDIA | gpu, computing, computer, equivalent experience, network, hardware, verification, join, electrical, deep learn |

Shared vocabulary follows the role mix: commercial words link OpenAI, Anthropic and Databricks; model, research and infrastructure words link OpenAI and Anthropic to NVIDIA. Distinctive vocabulary is each company's lane. Some of it is house style rather than a requirement ("judgment" at OpenAI, "equivalent experience" at NVIDIA). Removing stop words changed the TF-IDF scores only in the third decimal place and did not change any rank.

### Neighbours and voice

- NVIDIA's postings find OpenAI's 1.49 times as often as chance and Anthropic's 0.58 times; nobody's postings lean towards NVIDIA's (0.35 to 0.60).
- **Databricks has the most distinctive voice:** within 0.618 against at most 0.550 between. **Anthropic has none in embedding space:** its within score (0.514) is below its between scores with OpenAI (0.522) and Databricks (0.534).

### Role clusters

The silhouette is low and flat for every k (0.063 to 0.081); k = 9 scored highest (0.081). Postings do not form well-separated clusters, and the choice is fragile: a small change to the template cleaning changed the best k. Use the clusters as a rough grouping. They still line up with role categories (for example the chip-verification cluster is 69% Hardware Engineering, 514 of its 526 postings at NVIDIA).

**Where "Other" lands.** "Other" covers 76, 53, 33 and 142 open postings (70, 53, 32 and 139 unique). The largest share, 35% (104 unique postings), falls in the sales and business cluster, and 16% (47) in the customer-adoption cluster. Many "Other" roles look commercial (regional and partnership roles that the title rules do not catch), so they could be reassigned to Sales & Partnerships or Solutions & Field. Task 4's categories are not changed in this task.

### Trends

With 21 to 25 weekly changes per pair, every interval includes zero. OpenAI and Anthropic have the highest correlation (0.41) and the only p-value under 0.05 (0.044), but the bootstrap interval still includes zero, and with six pairs tested one such p-value is expected by chance. **This is weak evidence:** the data cannot show whether the four hire in step. It also ranks pairs differently from the other five views (Databricks and NVIDIA second here, last almost everywhere else), which is why it is left out of the headline combined score.

**Sensitivity: the week of 23 November.** In that week new roles (survivorship-adjusted) drop sharply at three companies together: OpenAI from 111.2 to 52.9, Anthropic from 42.3 to 10.5 and Databricks from 46.0 to 20.5 (`weekly_postings.csv`). The week coincides with US Thanksgiving (26 November); these data cannot say whether the holiday caused the drop. It is also the first week that depends on the 30 Nov snapshot, and Anthropic's 30 Nov snapshot shows no change from 26 Nov (0 roles opened, 0 closed; `snapshot_flows.csv`), so a quiet or unchanged feed may be part of it. It is the last complete week for those three, so leaving it out removes one weekly change per pair (25 to 24). NVIDIA's weekly series ends earlier, so its pairs do not change.

| Pair | All complete weeks | Week of 23 Nov left out |
|---|---|---|
| OpenAI / Anthropic | 0.41 [-0.03, 0.74], p = 0.044 | 0.36 [-0.10, 0.75], p = 0.086 |
| OpenAI / Databricks | -0.18 [-0.56, 0.27] | -0.32 [-0.64, 0.07] |
| OpenAI / NVIDIA | 0.04 [-0.41, 0.50] | 0.04 [-0.42, 0.50] |
| Anthropic / Databricks | -0.15 [-0.54, 0.30] | -0.25 [-0.64, 0.22] |
| Anthropic / NVIDIA | -0.05 [-0.47, 0.44] | -0.05 [-0.51, 0.40] |
| Databricks / NVIDIA | 0.21 [-0.19, 0.59] | 0.21 [-0.18, 0.58] |

(`similarity_scores.csv`, view `trends`.) Part of OpenAI and Anthropic's correlation comes from that shared drop: without it the correlation falls to 0.36 and its p-value rises above 0.05. Every interval still includes zero in both versions, so the conclusion does not change. The six-view combined score uses all complete weeks.

### Do the views agree?

On the top pair, yes: OpenAI and Anthropic rank 1 in all six. On the bottom pair, mostly: Databricks and NVIDIA rank 6 in four views, 5 on embeddings and 2 on trends. In the middle they disagree: OpenAI and NVIDIA rank 2 on role mix but 4 on skills, tech stack, TF-IDF and embeddings. The headline five-view score ranks OpenAI and Databricks third and OpenAI and NVIDIA fourth; the six-view score reverses them. Their intervals overlap in both, so that order is not a finding.

## 7. Limitations

- **Masking and template removal are judgement calls.** The lists are constants with reasons in `similarity.py`; the borderline entries are in section 2. Template removal loses up to 1.55% of skill mentions (Databricks).
- **MiniLM truncation and chunking.** The model reads 256 tokens, and 4,688 of 4,855 postings are longer, so they are chunked and mean-pooled. Mean-pooling weights every chunk equally and loses word order across chunks. Embedding scores sit in a narrow band (0.87 to 0.98), so read ranks and gaps, not levels.
- **Centroid cosine with self-pairs excluded** instead of the plain centroid cosine (section 2). The plain values are kept in the outputs.
- **Open roles only.** The scores describe demand today, not hiring history.
- **The trends view rests on 21 to 25 weekly changes,** survivorship-adjusted estimates (Task 5) with week-to-week dependence that the bootstrap ignores. One week (23 Nov) moves its largest correlation noticeably. Treat it as weak evidence; it is kept out of the headline combined score.
- **NVIDIA's snapshots lag** (latest 16 Nov, against 30 Nov for the others), so its open roles and weekly series stop earlier.
- **Task 4's regex skills feed two views** (skills and tech stack), so those two are not independent, and both combined scores count the skill signal twice.
- **The stop-word list is a judgement call.** "need" and "make" were added after seeing the term lists; other generic words ("bring", "turn", "run") remain and appear among the distinctive terms.
- **Clusters are weak** (silhouette at most 0.081) and the chosen k is sensitive to small changes.
- **Mix-standardised scores cover only the shared categories** (`coverage_a`, `coverage_b`): three categories for every Databricks pair.
- **Rerun order.** `similarity.py` checks against Task 6's `comparison_similarity.csv`, so rerun `compare.py` first after a new snapshot.
- **Four companies only.** "Similar" means relative to this set.
