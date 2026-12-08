# Task 4: Skill Extraction & Feature Engineering

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 4 November 2026, figures refreshed 8 December 2026: figures are to 8 Dec (NVIDIA to 16 Nov); see section 8

## 1. Summary

`src/extract_skills.py` finds skills in every English posting (6,187 of 6,204 at 8 Dec; 5,167 of 5,182 on 4 Nov) using **one shared taxonomy** (`src/skill_taxonomy.py`) of **158 skills in 14 categories**, applied identically to all four companies. It also tags each role's category from its title, and builds the feature tables Tasks 5 to 8 need. Walkthrough with charts: `notebooks/04_skills.ipynb`.

## 2. Method

**Taxonomy.** I seeded it from the data: the most frequent tech-looking terms in the cleaned postings (acronyms, CamelCase, `C++`-style tokens), then grouped them into categories, including the brief's examples (Cloud, ML, DevOps). NVIDIA's postings needed hardware and networking categories that a generic list wouldn't have.

| Category | Examples |
|---|---|
| Programming Languages | Python, C++, Go, Rust, SQL |
| ML Frameworks | PyTorch, JAX, TensorFlow, Ray |
| ML & AI Concepts | LLMs, RAG, fine-tuning, AI agents, RLHF, evals |
| LLM & Inference Tools | vLLM, TensorRT, Triton, MCP, LangChain |
| Data Engineering & Analytics | Spark, Kafka, Airflow, Snowflake, ETL |
| Databases | PostgreSQL, Redis, MongoDB |
| Cloud | AWS, GCP, Azure |
| DevOps & Infrastructure | Kubernetes, Docker, Terraform, CI/CD, Linux |
| GPU & HPC | CUDA, GPU, NCCL, MPI, InfiniBand |
| Hardware & Semiconductor | ASIC, RTL, SystemVerilog, PCIe, FPGA |
| Networking | TCP/IP, RoCE, BGP |
| Security | IAM, cryptography, SOC 2 / FedRAMP |
| Web & APIs | React, Node.js, REST, gRPC |
| Business & GTM | Salesforce, MEDDPICC, go-to-market |

**Matching.** Each skill is a regex matched against `cleaned_description` from Task 3, so boilerplate can't create fake skills. Short or ambiguous words use exact-case and context rules. I chose regex over an ML model because every match can be explained, it needs no labelled training data, and identical rules for every company keep the comparison fair. Fine-tuning a model is the brief's optional extra task.

**Role category.** Keyword rules on the job title, checked in order so specific roles win ("Research Engineer" is Research, "Solutions Architect" is Solutions & Field). 13 categories plus Other.

## 3. Validation

I read samples of real matches for every ambiguous skill. False positives found and fixed:

| Skill | Wrong match | Fix |
|---|---|---|
| Product management | "roadmap" in almost every role (43% of Databricks) | Exact phrase only |
| AI safety / alignment | "cross-functional alignment" (27% of Anthropic) | AI/model/value alignment, Alignment team, AI safety |
| Excel | "excel at building relationships" | Not followed by at/in/as/when |
| Transformers | electrical transformers in NVIDIA power roles | Only in ML context (Hugging Face, transformer models) |
| Embedded systems | "embedded in the team" | Only embedded systems/software/firmware/Linux |
| Data (role) | NVIDIA "Data Center" roles | Excludes "data center" |

Checked and accurate: Go (vs go-to-market), R (vs R&D), C (only in C/C++ or language lists), Rust, Swift, Ray (not ray tracing), JAX, Triton, MPI, Git, Spark (Databricks writes "Spark™").

Postings with no skill found are mostly non-technical, as expected: Marketing 42%, Corporate 36%, Program & Ops 29%, but only 3-4% of Engineering and Research roles.

## 4. Feature tables (`data/processed/`, all committed: no description text)

| File | What | Used in |
|---|---|---|
| `job_skills.csv` | One row per posting: `extracted_skills`, `skill_categories`, `tech_stack_tags`, `role_category`, `seniority_level`, `n_skills` | Tasks 5-9 |
| `skill_matrix.csv` | One row per posting, one 0/1 column per skill (the brief's `skill_frequency_vector`) | Tasks 6, 8 |
| `skill_frequency.csv` | Per company and skill: postings, share, rank | Tasks 6, 9 |
| `category_share.csv` | Per company and category: share of postings | Task 6 |
| `skill_trends_monthly.csv` | Per company, month and skill: share of that month's postings (months with 20+ postings) | Task 5 |
| `emerging_skills.csv` | Recent (last 90 days) vs older share per skill, with `emerging_skill_flag` | Tasks 5, 9 |

`tech_stack_tags` is the skill list without concept and business skills, matching the brief's example (AWS, Python, Kubernetes).

## 5. First findings

| Company | Skill fingerprint (share of postings) |
|---|---|
| NVIDIA | GPU 58%, Python 43%, C++ 29%, deep learning 26%, HPC 25%. 70% need GPU/HPC skills, 44% hardware |
| Databricks | AWS 42%, Azure 41%, Python 40%, GCP 37%, Spark 32%. 56% need data engineering, 43% cloud |
| Anthropic | LLMs 37%, Python 30%, go-to-market 27%, ML 17%, AI agents 15%, AI safety 11% |
| OpenAI | Go-to-market 27%, Python 27%, distributed systems 16%, observability 16%, AI agents 15% |

Python is the only skill that's common at all four. **AI agents** is the most even (13-17% everywhere), which suggests a shared industry direction.

**Early emerging signals** (recent vs older postings): NVIDIA AI agents 8% → 18%, inference 9% → 15%, Kubernetes 8% → 13%. Databricks Salesforce 4% → 13%, Snowflake 2% → 13% (a competitor's product, likely migration or partner roles), MEDDPICC 4% → 8%, which points to a sales push.

## 6. Limitations

- **Survivorship bias** (Task 2) affects the emerging flags: older postings that already closed are missing. Treat them as early signals; they get more reliable as snapshots build up.
- **A dictionary only finds what's in it.** New tools not in the taxonomy are missed. Re-run the term-frequency check (notebook) every few weeks and add new terms.
- **Mentioned ≠ required.** "Nice to have" and "required" skills count the same.
- **Own-product bias.** NVIDIA's own products (CUDA, TensorRT, NeMo) naturally appear mostly in NVIDIA postings. Databricks naming "Databricks" is excluded as a self-mention.
- **Role categories are rule-based.** About 6% to 7% of titles stay "Other" (6.7% at 8 Dec) (mostly regional heads and niche corporate roles).

## 7. Update, 20 November 2026

Two things changed: a fresh snapshot (20 Nov) and the NVIDIA posting-date fix (`build_dataset.py`, see `docs/TASK5_hiring_trends.md`). The section 5 figures above are from 4 Nov.

- **Postings analysed:** 5,839 English postings of 5,855 (was 5,167 of 5,182).
- **Skill shares:** the NVIDIA date fix changes no skill share, because shares use every posting. The only share changes come from new postings in later snapshots. Largest moves since the 4 Nov figures: OpenAI Go-to-market 27% to 30%, Python 27% to 24%; Databricks Snowflake up 1.4 points against the previous committed table. All under 3 points.
- **Date-based tables changed:** NVIDIA postings flagged `bulk_repost` (1,415 postings from 30 and 31 Oct, with unreliable dates) are now left out of `skill_trends_monthly.csv` and `emerging_skills.csv`. This removes the fake 30 Oct spike from them. The busy days of 2 and 3 Nov stay in: their requisition numbers are new, so those roles are genuine.

| Company | Top skills now (share of postings) |
|---|---|
| NVIDIA | GPU 58%, Python 43%, C++ 29%, deep learning 26%, HPC 25% |
| Databricks | AWS 43%, Azure 41%, Python 40%, GCP 38%, Spark 32% |
| Anthropic | LLMs 36%, Python 28%, go-to-market 26%, machine learning 16%, AI agents 15% |
| OpenAI | Go-to-market 30%, Python 24%, observability 15%, AI agents 15%, distributed systems 14% |

**Emerging signals now** (recent vs older): NVIDIA AI agents 9% to 20%, CI/CD 6% to 11%, observability 3% to 9%. Databricks Salesforce 4% to 14%, Snowflake 4% to 14%, enterprise sales 3% to 11%. The earlier NVIDIA signals for inference (11% to 15%) and Kubernetes (10% to 14%) sit just under the 1.5x flag threshold (ratios 1.40 and 1.44).

## 8. Update, 8 December 2026

Snapshots on 23, 26 and 30 Nov and 8 Dec added OpenAI, Anthropic and Databricks postings (NVIDIA's last snapshot is still 16 Nov: every run since has been rate-limited, see `docs/TASK5_hiring_trends.md`). The method and taxonomy are unchanged.

- **Postings analysed:** 6,187 English postings of 6,204 (5,960 of 5,977 on 30 Nov; 5,839 of 5,855 on 20 Nov).
- **Skill shares:** largest moves since 20 Nov are Anthropic Python 28% to 26% and OpenAI Python 24% to 23%. All under 3 points. Anthropic's go-to-market (27%) now ranks above Python (26%); Databricks' Python moved above Azure.

| Company | Top skills now (share of postings) |
|---|---|
| NVIDIA | GPU 58%, Python 43%, C++ 29%, deep learning 26%, HPC 25% |
| Databricks | AWS 42%, Python 41%, Azure 40%, GCP 38%, Spark 31% |
| Anthropic | LLMs 35%, go-to-market 27%, Python 26%, machine learning 16%, AI agents 14% |
| OpenAI | Go-to-market 30%, Python 23%, AI agents 15%, observability 14%, distributed systems 13% |

Six skills reach 5% of postings at all four companies: Python, machine learning, LLMs, AI agents, observability and distributed systems. AI agents is still the most even (13% to 17%).

**Emerging signals now** (recent vs older; the 90-day window moves with each snapshot, so NVIDIA's flags change even without new NVIDIA data): NVIDIA AI agents 13% to 19% (ratio 1.50, just at the threshold), observability 5% to 9%, distributed systems 4% to 8%. Databricks Salesforce 5% to 15%, Snowflake 6% to 13%, enterprise sales 4% to 10%, generative AI 9% to 13%. OpenAI enterprise sales 2% to 4%; Anthropic Salesforce 4% to 6%. NVIDIA inference (ratio 1.11), Kubernetes (1.40) and CI/CD (1.36) stay under the 1.5x flag. Flags per company: NVIDIA 18, Databricks 9, OpenAI 4, Anthropic 1.
