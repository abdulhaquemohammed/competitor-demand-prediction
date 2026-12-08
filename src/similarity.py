"""
Task 8: company similarity scoring.

Reads  data/processed/ (job_skills.csv, skill_matrix.csv, weekly_postings.csv, comparison_similarity.csv)
       data/interim/jobs_clean.csv (git-ignored: description text)
Writes data/processed/ (committed; aggregates, job-level cluster labels and 2D coordinates only):
  similarity_scores.csv          long: view x company pair: score, ci_low, ci_high (plus the combined score)
  similarity_matrices.csv        the 4x4 matrix of every view, stacked (view, company, one column per company)
  similarity_combined.csv        per pair: unweighted mean of the six views and each view's rank
  similarity_closest_peer.csv    per company and view: closest and second-closest peer, and whether their
                                 intervals overlap
  similarity_role_matched.csv    embedding similarity within matched role categories, plus a mix-standardised score
  similarity_neighbours.csv      where each company's postings find their 10 nearest other-company postings
  similarity_within_between.csv  mean pairwise similarity within each company and between each pair
  similarity_top_terms.csv       TF-IDF terms driving each pair's similarity, and each company's distinctive terms
  role_clusters.csv              job_id, company_name, role_cluster_id, cluster_label, x, y (UMAP)
  cluster_profile.csv            per cluster: size, companies, role categories, where "Other" lands
  role_cluster_silhouette.csv    silhouette score for every k tried
       docs/ (committed): similarity_population.csv, similarity_masking.csv, similarity_run_info.csv
       data/interim/embeddings_*.npz (git-ignored: per-posting embedding vectors)

Views, all scored the same way (4x4 matrix, 95% bootstrap interval from 1,000 resamples):
  skills          company mean of the binary skill_matrix rows, cosine           (as Task 6)
  role_categories role-category share vectors, cosine                             (as Task 6)
  tech_stack      tech_stack_tags share vectors, cosine; plus Jaccard of the tag sets used by >= 5% of open roles
  trends          Spearman correlation of week-on-week changes in the survivorship-adjusted weekly series
  tfidf           TF-IDF of masked, de-duplicated open-role text: centroid cosine (self-pairs excluded)
  embedding       all-MiniLM-L6-v2 sentence embeddings, chunked and mean-pooled: centroid cosine (same)
                  The plain centroid cosine is kept as a column; see centroid_cosine() for why it is not the score.

Population: open roles (job_status == active), English (Task 4). The structured views count one row per
posting, exactly as Task 6, so they reproduce its numbers. The text views use one row per unique
description (description_hash), so a role posted in several cities counts once.

Run:   python src/compare.py && python src/similarity.py
       python src/similarity.py --check-determinism   (runs the analysis twice and fails if outputs differ)
"""
import hashlib
import random
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from compare import MIN_SHARE              # Task 6's 5% threshold, reused for the tag-set Jaccard
from extract_skills import compile_taxonomy
from preprocess import KEEP, SENTENCE, to_nlp_text

ROOT = Path(__file__).resolve().parents[1]
P, INTERIM, DOCS = ROOT / "data/processed", ROOT / "data/interim", ROOT / "docs"

COMPANIES = ["OpenAI", "Anthropic", "Databricks", "NVIDIA"]
PAIRS = list(combinations(COMPANIES, 2))
VIEWS = ["skills", "role_categories", "tech_stack", "trends", "tfidf", "embedding"]
SEED = 8
N_BOOT = 1000
TASK6_TOL = 0.001          # skills and role views must match comparison_similarity.csv this closely
MIN_ROLE_N = 30            # role-matched: unique open roles needed per company in a category
CATCH_ALL = "Other"        # reported, but not used in the mix-standardised score (a mixed bag, not a role)
N_NEIGHBOURS = 10
K_RANGE = range(8, 21)     # KMeans k, chosen by silhouette
SPIKE_EXCLUDE = [("NVIDIA", "2026-11-02")]   # flagged spike week (Task 5), left out of the trends view
# Sensitivity: the week of 23 Nov drops sharply at OpenAI, Anthropic and Databricks at once. It coincides
# with US Thanksgiving (26 Nov). The trends view is also reported with that week left out.
SENSITIVITY_WEEK = "2026-11-23"
LONG_SENTENCE = 300
MAX_SKILL_LOSS = 0.02

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMB_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"   # pinned Hugging Face commit
TFIDF = dict(min_df=5, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+")
# TF-IDF stop words: scikit-learn's English list, plus two generic verbs that topped the shared-term
# lists ("need", "make"), minus the short technical tokens Task 3 keeps on purpose (of those, only
# "go", the Go language, is on scikit-learn's list). "it" stays a stop word, as the pronoun: uppercase
# "IT" (the department) is first mapped to the token "itdept", so it survives.
EXTRA_STOP = {"need", "make"}
IT_DEPT = "itdept"
TFIDF_STOP = sorted((set(ENGLISH_STOP_WORDS) - (KEEP - {"it"})) | EXTRA_STOP | {"maskorg", "maskproduct"})

# ---------------------------------------------------------------- masking
# Company and product names are replaced before TF-IDF and embeddings, so the text views measure what
# a role needs, not who wrote it. Each company names itself in most of its own roles and almost never
# in the others' (docs/similarity_masking.csv). Masking applies to every company's text.
MASK_ORG, MASK_PRODUCT = "MASKORG", "MASKPRODUCT"
MASK_PRODUCTS = {          # applied first, so "NVIDIA DRIVE" is masked before "NVIDIA"
    "ChatGPT": r"\bchat ?gpt\w*",
    "GPT model names": r"\bgpt(?:-?\d[\w.]*|s)?\b",
    "Codex": r"\bcodex\b",
    "Sora": r"\bsora\b",
    "DALL-E": r"\bdall[-· ]?e\b",
    "Claude": r"\bclaude(?:\.ai)?\b",
    # borderline: also a generic architecture term, but Databricks coined and markets it
    "Lakehouse": r"\blakehouses?\b",
    "Unity Catalog": r"\bunity catalog\b",
    "Lakebase / Lakeflow": r"\blake(?:base|flow)\b",
    "Mosaic AI / MosaicML": r"\bmosaic ?(?:ai|ml)\b",
    "Genie": r"\b(?:ai/bi )?genie\b",
    "Agent Bricks": r"\bagent bricks\b",
    # ambiguous product words only directly after the company name
    "NVIDIA platform names": r"\bnvidia(?:'s)? (?:drive|isaac|cosmos|grace|clara|holoscan|metropolis|riva|ai enterprise)\b",
    # borderline: DGX is a Task 4 skill, but it is a server product only NVIDIA sells
    "DGX / HGX / MGX": r"(?-i:\b[DHM]GX\b)",
    "GeForce / RTX / Quadro": r"\bgeforce\b|(?-i:\bRTX\b)|\bquadro\b",
    "Omniverse / Jetson / Isaac": r"\bomniverse\b|\bjetson\b|(?-i:\bIsaac\b)",
    "Cosmos (world models)": r"(?-i:\bCosmos\b)(?!\s*DB)",
    "GPU architecture names": r"\bgrace (?:hopper|blackwell|cpu)\b|(?-i:\b(?:Hopper|Blackwell|Rubin)\b)",
    "NIM": r"(?-i:\bNIMs?\b)",
    "BlueField / Spectrum-X / Mellanox / Cumulus": r"\bbluefield\b|\bspectrum-?x\b|\bmellanox\b|\bcumulus\b",
    "CUDA-X": r"\bcuda-x\b",
}
MASK_COMPANIES = {
    "OpenAI": r"\bopen ?ai(?:'s)?\b",
    "Anthropic": r"\banthropic(?:'s)?\b",
    "Databricks": r"\bdatabricks(?:'s)?\b",
    "NVIDIA": r"\bnvidia(?:'s|ns?)?\b",
}
# Kept on purpose: real skills in the shared Task 4 taxonomy that other employers ask for too, even
# where one company created them. Masking them would delete what the role needs.
NOT_MASKED = {
    "CUDA": "GPU programming skill, also asked for at OpenAI and Anthropic",
    "Spark": "Apache open-source engine used across the industry, although Databricks created it",
    "Delta Lake": "Linux Foundation open-source table format",
    "MLflow": "open-source ML lifecycle tool",
    "TensorRT": "inference SDK that other employers list",
    "Triton": "both NVIDIA's inference server and OpenAI's GPU language",
    "NVLink": "borderline: NVIDIA's proprietary interconnect, but a systems skill rather than a brand mention",
    "InfiniBand": "industry interconnect standard",
}

# ---------------------------------------------------------------- template text
# Task 3 removed sentences found in 10% or more of a company's postings. Reworded template text survives
# and, after masking, was the strongest company signal left. For the text views only: sentences on pay,
# office policy, relocation, visas, location and mission blurbs are dropped (in an unpunctuated bullet
# list over LONG_SENTENCE characters, only the part from the template phrase on), and template headers
# are cut as phrases. Checked: at most MAX_SKILL_LOSS of each company's skill mentions may be lost.
TEMPLATE_SENTENCE = re.compile(
    r"(?:the )?(?:annual |expected |base )*(?:salary|pay range|compensation (?:range|practices|will be determined)|"
    r"cash compensation|stipend)|"
    r"benefits package|hybrid work model|#li-|in[- ]office requirement|days in the office|location-based hybrid|"
    r"relocation (assistance|support)|visa sponsorship|sponsor visas|export control|legal status requirements|"
    r"hourly rate|minimum education|field of study|role is based in|deadline to apply|application deadline|"
    r"benefits? (all of )?humanity|artificial general intelligence|general-purpose artificial intelligence|"
    r"post-agi|agi-driven|toughest problems|mode of transportation|the data and ai company|fair and equitable|"
    r"(people|individuals) (in the world|on the planet) working for us|invention of the gpu|our invention|"
    r"visual cortex|opens up new universes|phenomenal people like you|what we can offer to you|reinvented itself",
    re.I)
TEMPLATE_HEADER = re.compile(
    r"ways to stand out from the crowd:?|what we need to see:?|(you might|you'll) thrive in this role if you( have)?:?|"
    r"what we look for:?|the impact you will have:?|key responsibilities:?|minimum qualifications:?|"
    r"preferred qualifications:?|about the (team|role):?|what you'll do:?|you may be a good fit if you( have)?:?|"
    r"strong candidates may also have:?|what you'll need:?|what we offer:?", re.I)

ORG_RX = re.compile("|".join(f"(?:{p})" for p in MASK_COMPANIES.values()), re.I)
PRODUCT_RX = re.compile("|".join(f"(?:{p})" for p in MASK_PRODUCTS.values()), re.I)
# lowercase forms of masked names that must not appear in the TF-IDF vocabulary
MASKED_TOKENS = {"openai", "anthropic", "databricks", "nvidia", "chatgpt", "gpt", "codex", "claude", "lakehouse",
                 "lakebase", "lakeflow", "omniverse", "geforce", "quadro", "bluefield", "mellanox", "jetson", "dgx"}


def strip_templates(text):
    kept = []
    for s in SENTENCE.split(text):
        m = TEMPLATE_SENTENCE.search(s)
        if not m:
            kept.append(s)
        elif len(s) > LONG_SENTENCE:
            kept.append(s[:m.start()])
    return re.sub(r"\s+", " ", TEMPLATE_HEADER.sub(" ", " ".join(kept))).strip()


def mask(text):
    text = PRODUCT_RX.sub(f" {MASK_PRODUCT} ", text)
    return re.sub(r"\s+", " ", ORG_RX.sub(f" {MASK_ORG} ", text)).strip()


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    import torch
    torch.manual_seed(SEED)


# ---------------------------------------------------------------- embeddings

def embed(texts):
    """Chunk each text at the model's token limit, embed the chunks, mean-pool per posting, L2-normalise.
    Cached in data/interim by a hash of model, revision and text: a changed input is re-embedded."""
    import sentence_transformers
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(EMB_MODEL, revision=EMB_REVISION, device=device)
    window = model.max_seq_length - 2                 # room for [CLS] and [SEP]
    tok = model.tokenizer
    ids = [tok(t, add_special_tokens=False, verbose=False)["input_ids"] for t in texts]
    keys = np.array([hashlib.sha256(f"{EMB_MODEL}|{EMB_REVISION}|{window}|{t}".encode()).hexdigest() for t in texts])
    cache = INTERIM / "embeddings_all-MiniLM-L6-v2.npz"
    store = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        store = dict(zip(z["key"], z["vec"]))
    todo = [i for i, k in enumerate(keys) if k not in store]
    if todo:
        seed_everything()
        chunks, owner = [], []
        for i in todo:
            seq = ids[i] or [tok.unk_token_id]
            for s in range(0, len(seq), window):
                chunks.append(tok.decode(seq[s:s + window])); owner.append(i)
        print(f"Embedding {len(todo)} postings ({len(chunks)} chunks) on {device} ...")
        vec = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                           convert_to_numpy=True)
        owner = np.array(owner)
        for i in todo:
            store[keys[i]] = normalize(vec[owner == i].mean(0, keepdims=True))[0].astype(np.float32)
        keep = set(keys)                               # drop vectors for texts no longer in the input
        store = {k: v for k, v in store.items() if k in keep}
        np.savez_compressed(cache, key=np.array(list(store)), vec=np.stack(list(store.values())))
    info = dict(device=device, sentence_transformers=sentence_transformers.__version__, torch=torch.__version__,
                token_window=window, postings_chunked=int(sum(len(x) > window for x in ids)),
                chunks_total=int(sum(max(1, -(-len(x) // window)) for x in ids)),
                median_tokens=float(np.median([len(x) for x in ids])))
    return np.stack([store[k] for k in keys]), info


# ---------------------------------------------------------------- statistics

def bc_interval(boot, point):
    """95% bias-corrected percentile bootstrap interval (Efron 1987)."""
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    b = len(boot)
    p = np.clip((boot < point).mean() + 0.5 * (boot == point).mean(), 1 / (b + 1), b / (b + 1))
    z0 = norm.ppf(p)
    return float(np.quantile(boot, norm.cdf(2 * z0 - 1.96))), float(np.quantile(boot, norm.cdf(2 * z0 + 1.96)))


def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def quad(WA, K, WB):
    return ((WA @ K) * WB).sum(1)


def plain_centroid_cosine(WA, WB, KAA, KBB, KAB):
    """Cosine between weighted centroids, from Gram matrices of L2-normalised rows."""
    return quad(WA, KAB, WB) / np.sqrt(quad(WA, KAA, WA) * quad(WB, KBB, WB))


def centroid_cosine(WA, WB, KAA, KBB, KAB):
    """Centroid cosine with self-pairs left out of each centroid's length: mean cosine between the two
    companies' postings over the root of each company's mean cosine between its own distinct postings.
    The plain centroid cosine counts each posting's similarity to itself (1.0) in its centroid's length,
    which shrinks the score for smaller samples, and resampling with replacement shrinks it further, so
    its bootstrap intervals miss the point estimate. This version does not depend on sample size."""
    return between_mean(WA, WB, KAB) / np.sqrt(within_mean(WA, KAA) * within_mean(WB, KBB))


def within_mean(W, K):
    """Mean cosine between distinct postings (self-pairs and resampled copies excluded)."""
    w2 = (W ** 2).sum(1)
    return (quad(W, K, W) - w2) / (W.sum(1) ** 2 - w2)


def between_mean(WA, WB, KAB):
    return quad(WA, KAB, WB) / (WA.sum(1) * WB.sum(1))


def gram(A, B):
    g = A @ B.T
    return np.asarray(g.todense() if hasattr(g, "todense") else g, dtype=np.float64)


def boot_weights(rng, n):
    """Row 0: every posting once (the point estimate). Rows 1..N_BOOT: resamples with replacement."""
    return np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)]).astype(np.float64)


BOUNDED = {"cosine", "centroid_cosine", "tag_set_jaccard"}   # true value cannot exceed 1 (Cauchy-Schwarz)


def row(view, metric, a, b, v, **extra):
    lo, hi = bc_interval(v[1:], v[0])
    if metric in BOUNDED:
        hi = min(hi, 1.0)
    return dict(view=view, metric=metric, company_a=a, company_b=b, score=float(v[0]), ci_low=lo, ci_high=hi, **extra)


# ---------------------------------------------------------------- analysis

def load():
    jobs = pd.read_csv(P / "job_skills.csv", dtype={"job_id": str})
    mx = pd.read_csv(P / "skill_matrix.csv", dtype={"job_id": str})
    text = pd.read_csv(INTERIM / "jobs_clean.csv", dtype={"job_id": str},
                       usecols=["company_name", "job_id", "description_hash", "cleaned_description", "nlp_text",
                                "last_seen"])
    df = jobs.merge(text, on=["company_name", "job_id"], how="left", validate="one_to_one")
    if df.description_hash.isna().any():
        raise SystemExit("job_skills rows missing from jobs_clean.csv: rerun preprocess.py and extract_skills.py")
    df = df.merge(mx, on=["company_name", "job_id"], how="left", validate="one_to_one")
    skills = [c for c in mx.columns if c not in ("company_name", "job_id")]
    last_snapshot = pd.to_datetime(text.groupby("company_name").last_seen.max()).dt.normalize()
    return df, skills, last_snapshot


def analyse():
    seed_everything()
    rng = np.random.default_rng(SEED)
    df, skills, last_snapshot = load()
    compiled = compile_taxonomy()
    out, recs = {}, []

    # ---- populations
    opa = df[df.job_status == "active"].reset_index(drop=True).copy()        # per posting (Task 6)
    n_open = opa.groupby("company_name").size().reindex(COMPANIES)
    opn = opa.drop_duplicates(["company_name", "description_hash"]).reset_index(drop=True).copy()   # text views
    n_unique = opn.groupby("company_name").size().reindex(COMPANIES)
    rows_p = {c: np.flatnonzero(opa.company_name.to_numpy(dtype=object) == c) for c in COMPANIES}
    rows_u = {c: np.flatnonzero(opn.company_name.to_numpy(dtype=object) == c) for c in COMPANIES}
    Wp = {c: boot_weights(rng, len(rows_p[c])) for c in COMPANIES}
    Wu = {c: boot_weights(rng, len(rows_u[c])) for c in COMPANIES}

    # ---- structured views (per posting, as Task 6)
    S = opa[skills].to_numpy(float)
    roles = sorted(opa.role_category.unique())
    R = (opa.role_category.to_numpy(dtype=object)[:, None] == np.array(roles, dtype=object)[None, :]).astype(float)
    tag_lists = opa.tech_stack_tags.fillna("").str.split("; ").map(lambda t: [x for x in t if x])
    tags = sorted({t for l in tag_lists for t in l})
    T = np.array([[t in set(l) for t in tags] for l in tag_lists], dtype=float)
    shares = {}
    for view, M in (("skills", S), ("role_categories", R), ("tech_stack", T)):
        shares[view] = {c: (Wp[c] @ M[rows_p[c]]) / Wp[c].sum(1, keepdims=True) for c in COMPANIES}
        for a, b in PAIRS:
            recs.append(row(view, "cosine", a, b, cos_rows(shares[view][a], shares[view][b])))
    for a, b in PAIRS:      # Jaccard of the tag sets used by >= MIN_SHARE of open roles
        A, B = shares["tech_stack"][a] >= MIN_SHARE, shares["tech_stack"][b] >= MIN_SHARE
        recs.append(row("tech_stack", "tag_set_jaccard", a, b, (A & B).sum(1) / (A | B).sum(1)))

    # ---- trends: Spearman of week-on-week changes, complete weeks, spike week excluded, weeks resampled
    wk = pd.read_csv(P / "weekly_postings.csv", parse_dates=["week_start"])
    wk = wk[wk.week_start + pd.Timedelta(days=7) <= wk.company_name.map(last_snapshot)]
    piv = wk.pivot(index="week_start", columns="company_name", values="new_roles_adjusted")[COMPANIES]
    for c, w in SPIKE_EXCLUDE:
        piv.loc[pd.Timestamp(w), c] = np.nan
    chg = piv.diff()
    piv_s = piv.copy()
    piv_s.loc[piv_s.index == pd.Timestamp(SENSITIVITY_WEEK)] = np.nan
    trend_n = {}
    for metric, ch in (("spearman_weekly_change", chg),
                       ("spearman_weekly_change_excl_week_2026-11-23", piv_s.diff())):
        for a, b in PAIRS:
            d = ch[[a, b]].dropna().to_numpy()
            n = len(d)
            if metric == "spearman_weekly_change":
                trend_n[a, b] = n
            res = spearmanr(d[:, 0], d[:, 1])
            idx = rng.integers(0, n, size=(N_BOOT, n))
            boot = np.array([spearmanr(d[i, 0], d[i, 1]).statistic for i in idx])
            v = np.concatenate([[res.statistic], boot])
            recs.append(row("trends", metric, a, b, v, p_value=float(res.pvalue), n_weeks=n))

    # ---- text: template removal, masking, TF-IDF and embeddings on unique open roles
    opn["stripped"] = opn.cleaned_description.fillna("").map(strip_templates)
    opn["masked"] = opn.stripped.map(mask)
    opn["tfidf_text"] = opn.masked.str.replace(r"\bIT\b", f" {IT_DEPT} ", regex=True).map(to_nlp_text)
    opn["emb_text"] = (opn.masked.str.replace(MASK_ORG, "the company", regex=False)
                       .str.replace(MASK_PRODUCT, "the product", regex=False))
    vec = TfidfVectorizer(stop_words=TFIDF_STOP, **TFIDF)
    X = normalize(vec.fit_transform(opn.tfidf_text))
    vocab = np.array(vec.get_feature_names_out())
    E, emb_info = embed(opn.emb_text.tolist())
    K = {"tfidf": {}, "embedding": {}}
    for a in COMPANIES:
        for b in COMPANIES:
            K["tfidf"][a, b] = gram(X[rows_u[a]], X[rows_u[b]])
            K["embedding"][a, b] = gram(E[rows_u[a]], E[rows_u[b]])
    wb = []
    for view in ("tfidf", "embedding"):
        k = K[view]
        for a, b in PAIRS:
            plain = plain_centroid_cosine(Wu[a][:1], Wu[b][:1], k[a, a], k[b, b], k[a, b])[0]
            recs.append(row(view, "centroid_cosine", a, b, centroid_cosine(Wu[a], Wu[b], k[a, a], k[b, b], k[a, b]),
                            plain_centroid_cosine=float(plain)))
            wb.append(row(view, "between", a, b, between_mean(Wu[a], Wu[b], k[a, b])))
        for c in COMPANIES:
            wb.append(row(view, "within", c, c, within_mean(Wu[c], k[c, c])))
    scores = pd.DataFrame(recs)

    # ---- combined. Headline: unweighted mean of the five cosine views (all on [0, 1]). Secondary: the
    # mean of all six, adding the trends Spearman correlation (on [-1, 1], every interval includes zero).
    main_metric = {"skills": "cosine", "role_categories": "cosine", "tech_stack": "cosine",
                   "trends": "spearman_weekly_change", "tfidf": "centroid_cosine", "embedding": "centroid_cosine"}
    # replicate vectors for the combined interval: the same posting resamples as above
    rep = {}
    for view in ("skills", "role_categories", "tech_stack"):
        for a, b in PAIRS:
            rep[view, a, b] = cos_rows(shares[view][a], shares[view][b])
    for a, b in PAIRS:
        rep["tfidf", a, b] = centroid_cosine(Wu[a], Wu[b], K["tfidf"][a, a], K["tfidf"][b, b], K["tfidf"][a, b])
        rep["embedding", a, b] = centroid_cosine(Wu[a], Wu[b], K["embedding"][a, a], K["embedding"][b, b],
                                                 K["embedding"][a, b])
    trend_boot = {}
    rng_t = np.random.default_rng(SEED + 1)            # trends replicates for the combined score
    for a, b in PAIRS:
        d = chg[[a, b]].dropna().to_numpy()
        idx = rng_t.integers(0, len(d), size=(N_BOOT, len(d)))
        trend_boot[a, b] = np.concatenate([[spearmanr(d[:, 0], d[:, 1]).statistic],
                                           [spearmanr(d[i, 0], d[i, 1]).statistic for i in idx]])
    five = ("skills", "role_categories", "tech_stack", "tfidf", "embedding")
    stack5 = {(a, b): np.vstack([rep[w, a, b] for w in five]) for a, b in PAIRS}
    for a, b in PAIRS:
        recs.append(row("combined", "mean_of_five_views", a, b, stack5[a, b].mean(axis=0)))
    for a, b in PAIRS:
        recs.append(row("combined_six", "mean_of_six_views", a, b,
                        np.vstack([stack5[a, b], trend_boot[a, b]]).mean(axis=0)))
    scores = pd.DataFrame(recs)
    main = scores[scores.view.isin(["combined", "combined_six"]) |
                  scores.apply(lambda r: r.view in main_metric and r.metric == main_metric[r.view], axis=1)]
    comb = main.pivot_table(index=["company_a", "company_b"], columns="view", values="score")
    for v in VIEWS + ["combined", "combined_six"]:
        comb[f"rank_{v}"] = comb[v].rank(ascending=False, method="min").astype(int)
    comb = comb.reset_index()[["company_a", "company_b", "combined", "rank_combined", "combined_six",
                               "rank_combined_six"] + [x for v in VIEWS for x in (v, f"rank_{v}")]]
    out["similarity_combined"] = comb

    # ---- matrices (4x4 per view, diagonal 1: a company is identical to itself)
    mats = []
    for v in VIEWS + ["combined", "combined_six"]:
        s = main[main.view == v]
        m = pd.DataFrame(1.0, index=COMPANIES, columns=COMPANIES)
        for r in s.itertuples():
            m.loc[r.company_a, r.company_b] = m.loc[r.company_b, r.company_a] = r.score
        mats.append(m.rename_axis("company").reset_index().assign(view=v))
    out["similarity_matrices"] = pd.concat(mats)[["view", "company"] + COMPANIES]

    # ---- closest peer and whether it is clearly separated from the second closest
    cp = []
    for v in VIEWS + ["combined", "combined_six"]:
        s = main[main.view == v]
        for c in COMPANIES:
            peers = s[(s.company_a == c) | (s.company_b == c)].copy()
            peers["peer"] = np.where(peers.company_a == c, peers.company_b, peers.company_a)
            peers = peers.sort_values("score", ascending=False).reset_index(drop=True)
            first, second = peers.iloc[0], peers.iloc[1]
            cp.append(dict(view=v, company_name=c, closest=first.peer, closest_score=first.score,
                           closest_ci_low=first.ci_low, closest_ci_high=first.ci_high, second=second.peer,
                           second_score=second.score, second_ci_low=second.ci_low, second_ci_high=second.ci_high,
                           clearly_separated=bool(first.ci_low > second.ci_high)))
    out["similarity_closest_peer"] = pd.DataFrame(cp)

    # ---- role-matched embedding similarity (and a mix-standardised score per pair)
    role_u = opn.role_category.to_numpy(dtype=object)
    counts = pd.crosstab(opn.role_category, opn.company_name).reindex(columns=COMPANIES, fill_value=0)
    eligible = counts[(counts >= MIN_ROLE_N).sum(axis=1) >= 2]
    rm = []
    k = K["embedding"]
    for g in eligible.index:
        for a, b in PAIRS:
            if min(counts.loc[g, a], counts.loc[g, b]) < MIN_ROLE_N:
                continue
            ia, ib = np.flatnonzero(role_u[rows_u[a]] == g), np.flatnonzero(role_u[rows_u[b]] == g)
            v = centroid_cosine(Wu[a][:, ia], Wu[b][:, ib], k[a, a][np.ix_(ia, ia)], k[b, b][np.ix_(ib, ib)],
                                k[a, b][np.ix_(ia, ib)])
            plain = plain_centroid_cosine(Wu[a][:1, ia], Wu[b][:1, ib], k[a, a][np.ix_(ia, ia)],
                                          k[b, b][np.ix_(ib, ib)], k[a, b][np.ix_(ia, ib)])[0]
            rm.append(row("embedding", "centroid_cosine", a, b, v, role_category=g, n_a=len(ia), n_b=len(ib),
                          catch_all=g == CATCH_ALL, plain_centroid_cosine=float(plain)))
    rmd = pd.DataFrame(rm)
    for a, b in PAIRS:      # both companies reweighted to the same role mix, over their shared non-catch-all categories
        shared = sorted(rmd[(rmd.company_a == a) & (rmd.company_b == b) & ~rmd.catch_all].role_category)
        if not shared:
            continue
        ga, gb = role_u[rows_u[a]], role_u[rows_u[b]]
        target = np.array([((ga == g).mean() + (gb == g).mean()) / 2 for g in shared])
        target /= target.sum()

        def standardise(W, groups):
            o = np.zeros_like(W)
            for g, t in zip(shared, target):
                m = groups == g
                o[:, m] = W[:, m] * (t / W[:, m].sum(1, keepdims=True))
            return o
        v = centroid_cosine(standardise(Wu[a], ga), standardise(Wu[b], gb), k[a, a], k[b, b], k[a, b])
        unadjusted = float(centroid_cosine(Wu[a][:1], Wu[b][:1], k[a, a], k[b, b], k[a, b])[0])
        rm.append(row("embedding", "centroid_cosine", a, b, v, role_category="ALL (mix-standardised)",
                      unadjusted_score=unadjusted, mix_effect=float(v[0]) - unadjusted,
                      n_a=int(np.isin(ga, shared).sum()), n_b=int(np.isin(gb, shared).sum()), catch_all=False,
                      n_categories=len(shared), coverage_a=float(np.isin(ga, shared).mean()),
                      coverage_b=float(np.isin(gb, shared).mean())))
    out["similarity_role_matched"] = pd.DataFrame(rm)[[
        "role_category", "view", "metric", "company_a", "company_b", "score", "ci_low", "ci_high", "n_a", "n_b",
        "catch_all", "n_categories", "coverage_a", "coverage_b", "unadjusted_score", "mix_effect",
        "plain_centroid_cosine"]]

    # ---- cross-company nearest neighbours (embedding)
    comp_u = opn.company_name.to_numpy(dtype=object)
    sim_all = E @ E.T
    nb = []
    for c in COMPANIES:
        others = comp_u != c
        pool = pd.Series(comp_u[others]).value_counts(normalize=True).reindex(COMPANIES)
        cand = np.flatnonzero(others)
        top = np.argsort(-sim_all[np.ix_(rows_u[c], cand)], axis=1, kind="stable")[:, :N_NEIGHBOURS]
        from_c = comp_u[cand][top]                                    # postings x 10 company names
        frac = np.column_stack([(from_c == o).mean(1) for o in COMPANIES])   # per posting
        for j, o in enumerate(COMPANIES):
            if o == c:
                continue
            v = (Wu[c] @ frac[:, j]) / Wu[c].sum(1) / pool[o]
            nb.append(row("embedding", "neighbour_ratio", c, o, v, share_of_neighbours=float(frac[:, j].mean()),
                          share_of_pool=float(pool[o])))
    out["similarity_neighbours"] = pd.DataFrame(nb).rename(columns={"company_a": "company_name",
                                                                    "company_b": "neighbour_company"})
    out["similarity_within_between"] = pd.DataFrame(wb).rename(columns={"metric": "kind"})

    # ---- top terms: pair drivers (largest products of normalised centroid weights) and distinctive terms
    cen = {c: np.asarray(X[rows_u[c]].mean(0)).ravel() for c in COMPANIES}
    cen = {c: v / np.linalg.norm(v) for c, v in cen.items()}
    tt = []
    for a, b in PAIRS:
        prod = cen[a] * cen[b]
        for r, i in enumerate(np.argsort(-prod, kind="stable")[:15], 1):
            tt.append(dict(kind="pair_shared", company_a=a, company_b=b, rank=r, term=vocab[i],
                           value=prod[i], share_of_cosine=prod[i] / prod.sum()))
    for c in COMPANIES:
        diff = cen[c] - np.mean([cen[o] for o in COMPANIES if o != c], axis=0)
        for r, i in enumerate(np.argsort(-diff, kind="stable")[:15], 1):
            tt.append(dict(kind="company_distinctive", company_a=c, company_b="", rank=r, term=vocab[i],
                           value=diff[i], share_of_cosine=np.nan))
    out["similarity_top_terms"] = pd.DataFrame(tt)

    # ---- role clusters: KMeans on embeddings, k by silhouette; labels from TF-IDF terms; UMAP coordinates
    sil = []
    fits = {}
    for kk in K_RANGE:
        km = KMeans(n_clusters=kk, n_init=10, random_state=SEED).fit(E)
        fits[kk] = km.labels_
        sil.append(dict(k=kk, silhouette=float(silhouette_score(E, km.labels_, metric="cosine"))))
    sil = pd.DataFrame(sil)
    best_k = int(sil.loc[sil.silhouette.idxmax(), "k"])
    lab = fits[best_k]
    overall = np.asarray(X.mean(0)).ravel()
    names = {}
    for cl in range(best_k):
        lift = np.asarray(X[lab == cl].mean(0)).ravel() - overall
        names[cl] = ", ".join(vocab[np.argsort(-lift, kind="stable")[:4]])
    import umap
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED, n_jobs=1,
                   compatibility_layout=True).fit_transform(E)
    per_desc = pd.DataFrame({"company_name": opn.company_name, "description_hash": opn.description_hash,
                             "role_cluster_id": lab, "x": xy[:, 0].round(4), "y": xy[:, 1].round(4)})
    rc = opa[["job_id", "company_name", "description_hash", "role_category"]].merge(
        per_desc, on=["company_name", "description_hash"], how="left", validate="many_to_one")
    rc["cluster_label"] = rc.role_cluster_id.map(names)
    out["role_clusters"] = rc[["job_id", "company_name", "role_cluster_id", "cluster_label", "x", "y"]]
    prof = pd.crosstab(opn.assign(c=lab).c, opn.role_category).reindex(columns=roles, fill_value=0)
    prof.columns = [f"n_{c}" for c in prof.columns]
    by_co = pd.crosstab(lab, opn.company_name).reindex(columns=COMPANIES, fill_value=0)
    by_co.columns = [f"n_{c}" for c in by_co.columns]
    cprof = pd.concat([by_co, prof], axis=1).rename_axis("role_cluster_id").reset_index()
    cprof.insert(1, "cluster_label", cprof.role_cluster_id.map(names))
    cprof.insert(2, "n_postings", np.bincount(lab, minlength=best_k))
    non_other = [c for c in prof.columns if c != f"n_{CATCH_ALL}"]
    cprof.insert(3, "dominant_role_category", cprof[non_other].idxmax(axis=1).str[2:])
    cprof.insert(4, "dominant_share", (cprof[non_other].max(axis=1) / cprof.n_postings))
    cprof.insert(5, "share_of_all_other", cprof[f"n_{CATCH_ALL}"] / cprof[f"n_{CATCH_ALL}"].sum())
    out["cluster_profile"] = cprof
    out["role_cluster_silhouette"] = sil.assign(chosen=sil.k == best_k)

    out["similarity_scores"] = scores[["view", "metric", "company_a", "company_b", "score", "ci_low", "ci_high",
                                       "p_value", "n_weeks", "plain_centroid_cosine"]]

    # ---- docs: population, masking audit, run information
    def skill_set(t):
        return {s for s, (_, rx) in compiled.items() if rx.search(t)}
    lost = [len(skill_set(a) - skill_set(b)) for a, b in zip(opn.cleaned_description.fillna(""), opn.stripped)]
    had = [len(skill_set(a)) for a in opn.cleaned_description.fillna("")]
    g = opn.assign(lost=lost, had=had).groupby("company_name")
    out["docs/similarity_population"] = pd.DataFrame({
        "open_roles": n_open, "duplicate_rows_removed": n_open - n_unique, "unique_open_roles": n_unique,
        "template_chars_removed_pct": 100 - 100 * g.stripped.apply(lambda s: s.str.len().sum())
                                      / g.cleaned_description.apply(lambda s: s.fillna("").str.len().sum()),
        "skill_mentions_lost_pct": 100 * g.lost.sum() / g.had.sum(),
        "other_postings": opa[opa.role_category == CATCH_ALL].groupby("company_name").size(),
        "other_unique": opn[opn.role_category == CATCH_ALL].groupby("company_name").size(),
        # "it" audit: uppercase IT (the department, kept as itdept) against lowercase or capitalised "it"
        # (the pronoun, now a stop word), counted as word occurrences in the masked text
        "it_upper_mentions": g.masked.apply(lambda s: s.str.count(r"\bIT\b").sum()),
        "it_pronoun_mentions": g.masked.apply(lambda s: s.str.count(r"\b(?:it|It)\b").sum()),
    }).reindex(COMPANIES).rename_axis("company_name").reset_index()
    mrows = []
    for name, pat in {**MASK_COMPANIES, **MASK_PRODUCTS}.items():
        rx = re.compile(pat, re.I)
        for c in COMPANIES:
            t = opn.loc[rows_u[c]]
            mrows.append(dict(name=name, kind="company" if name in MASK_COMPANIES else "product", company_name=c,
                              pct_roles_before=100 * t.cleaned_description.fillna("").str.contains(rx).mean(),
                              pct_roles_after=100 * t.masked.str.contains(rx).mean()))
    for name in NOT_MASKED:
        rx = re.compile(rf"\b{re.escape(name)}\b", re.I)
        for c in COMPANIES:
            t = opn.loc[rows_u[c]]
            mrows.append(dict(name=name, kind="kept", company_name=c,
                              pct_roles_before=100 * t.cleaned_description.fillna("").str.contains(rx).mean(),
                              pct_roles_after=100 * t.masked.str.contains(rx).mean()))
    out["docs/similarity_masking"] = pd.DataFrame(mrows)
    info = dict(embedding_model=EMB_MODEL, embedding_revision=EMB_REVISION, **emb_info, seed=SEED, n_boot=N_BOOT,
                tfidf_min_df=TFIDF["min_df"], tfidf_max_df=TFIDF["max_df"], tfidf_vocabulary=len(vocab),
                tfidf_stop_words=len(TFIDF_STOP), tfidf_extra_stop_words=" ".join(sorted(EXTRA_STOP)),
                trends_sensitivity_week=SENSITIVITY_WEEK,
                min_share_tag_set=MIN_SHARE, min_role_n=MIN_ROLE_N, n_neighbours=N_NEIGHBOURS,
                k_min=min(K_RANGE), k_max=max(K_RANGE), chosen_k=best_k,
                chosen_silhouette=float(sil.silhouette.max()), task6_tolerance=TASK6_TOL,
                trend_weeks_min=min(trend_n.values()), trend_weeks_max=max(trend_n.values()),
                embeddings=len(E), unique_open_roles_total=int(n_unique.sum()))
    out["docs/similarity_run_info"] = pd.DataFrame({"parameter": list(info), "value": [str(v) for v in info.values()]})

    extra = checks(out, scores, main, opn, opa, X, E, vocab, n_unique, skills, df)
    out["docs/similarity_run_info"] = pd.concat([out["docs/similarity_run_info"], pd.DataFrame(
        {"parameter": list(extra), "value": [str(v) for v in extra.values()]})], ignore_index=True)
    return out


def round_floats(d):
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    return d


def checks(out, scores, main, opn, opa, X, E, vocab, n_unique, skills, df):
    print("\nSanity checks")
    failed = []

    def check(name, passed, detail=""):
        print(f"  [{'ok' if passed else 'FAIL'}] {name} {detail}")
        if not passed:
            failed.append(name)

    m = out["similarity_matrices"]
    sym = all(np.allclose(g[COMPANIES].to_numpy(), g[COMPANIES].to_numpy().T) for _, g in m.groupby("view"))
    check("matrices symmetric", sym)
    check("diagonal is 1 in every matrix", all(np.allclose(np.diag(g[COMPANIES].to_numpy()), 1) for _, g in m.groupby("view")))
    cos = scores[scores.metric.isin(["cosine", "centroid_cosine", "tag_set_jaccard"])]
    check("cosine and Jaccard scores in [0, 1]", cos.score.between(0, 1).all() and cos.ci_low.ge(0).all()
          and cos.ci_high.le(1).all())
    check("Spearman and combined scores in [-1, 1]", scores.score.between(-1, 1).all())

    t6 = pd.read_csv(P / "comparison_similarity.csv")
    t6 = t6[t6.view.isin(["skills", "role_categories"])].merge(
        scores[scores.metric == "cosine"], on=["view", "company_a", "company_b"])
    diff = (t6.score - t6.cosine).abs().max()
    check(f"skills and role views match Task 6 within {TASK6_TOL}", len(t6) == 12 and diff <= TASK6_TOL,
          f"(largest difference {diff:.4f}; if this fails, rerun compare.py first)")

    left = int(opn.masked.str.contains(ORG_RX).sum() + opn.masked.str.contains(PRODUCT_RX).sum()
               + opn.emb_text.str.contains(ORG_RX).sum() + opn.emb_text.str.contains(PRODUCT_RX).sum())
    bad_vocab = sorted({t for v in vocab for t in v.split()} & MASKED_TOKENS)
    check("no masked term left in the text fed to TF-IDF and embeddings", left == 0 and not bad_vocab,
          f"({left} texts; vocabulary hits {bad_vocab})")
    tt = out["similarity_top_terms"]
    stop_hits = sorted({t for term in tt.term for t in str(term).split()} & set(TFIDF_STOP))
    check("no stop word in similarity_top_terms", not stop_hits, f"({stop_hits})")
    check(f"IT (the department) kept as '{IT_DEPT}' in the TF-IDF vocabulary", IT_DEPT in set(vocab))
    pop = out["docs/similarity_population"]
    check(f"template removal loses under {MAX_SKILL_LOSS:.0%} of skill mentions per company",
          (pop.skill_mentions_lost_pct < 100 * MAX_SKILL_LOSS).all(), f"(largest {pop.skill_mentions_lost_pct.max():.2f}%)")
    check("embedding count equals de-duplicated posting count", len(E) == int(n_unique.sum()) == len(opn),
          f"({len(E)} embeddings, {int(n_unique.sum())} unique open roles)")
    check("one row per company and description_hash in the text population",
          not opn.duplicated(["company_name", "description_hash"]).any())
    check("duplicates: unique + removed = open roles",
          (pop.unique_open_roles + pop.duplicate_rows_removed == pop.open_roles).all())

    for name, d in out.items():
        cols = [c for c in ("company_name", "company_a", "company_b", "company", "neighbour_company") if c in d.columns]
        if name in ("role_cluster_silhouette", "docs/similarity_run_info"):
            continue
        if name == "cluster_profile":
            found = {c[2:] for c in d.columns if c[2:] in COMPANIES}
        else:
            found = set(pd.unique(d[cols].to_numpy().ravel())) - {""}
        check(f"{name}: all four companies", set(COMPANIES) <= found)

    ci_tables = {"similarity_scores": out["similarity_scores"], "similarity_role_matched": out["similarity_role_matched"],
                 "similarity_neighbours": out["similarity_neighbours"],
                 "similarity_within_between": out["similarity_within_between"]}
    for name, d in ci_tables.items():
        r = round_floats(d)
        inside = (r.ci_low <= r.score) & (r.score <= r.ci_high)
        check(f"{name}: bootstrap intervals contain the point estimate", inside.all(),
              "" if inside.all() else f"({(~inside).sum()} rows outside)\n" + r[~inside].to_string())

    # leakage: no description text and no embedding vectors in data/processed
    sample = opn.cleaned_description.dropna().sample(300, random_state=SEED)
    snippets = [s[:80] for t in sample for s in SENTENCE.split(t) if len(s) >= 80][:500]
    leaks = []
    for name, d in out.items():
        if name.startswith("docs/"):
            continue
        blob = d.to_csv(index=False)
        maxlen = d.select_dtypes(exclude="number").astype(str).map(len).to_numpy().max(initial=0)
        nfloat = sum(pd.api.types.is_float_dtype(d[c]) for c in d.columns)
        if maxlen > 200 or nfloat > 30 or any(s in blob for s in snippets):
            leaks.append(name)
    check("no description text or embedding vectors in data/processed outputs", not leaks, f"{leaks}")
    if failed:
        raise SystemExit(f"sanity check failed: {failed}")
    return {"task6_max_difference": round(float(diff), 4), "sanity_checks_passed": "all"}


def write(out):
    for name, d in out.items():
        path = (ROOT / f"{name}.csv") if name.startswith("docs/") else (P / f"{name}.csv")
        round_floats(d).to_csv(path, index=False)


def digest(out):
    return hashlib.sha256("".join(round_floats(out[k]).to_csv(index=False) for k in sorted(out)).encode()).hexdigest()


def report(out):
    s = out["similarity_scores"]
    pd.set_option("display.width", 200)
    print("\nPopulation"); print(round_floats(out["docs/similarity_population"]).to_string(index=False))
    print("\nOpenAI against each company (score [95% interval])")
    o = s[(s.company_a == "OpenAI")]
    print(o.assign(v=o.apply(lambda r: f"{r.score:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
          .pivot(index=["view", "metric"], columns="company_b", values="v").to_string())
    print("\nCombined and ranks"); print(round_floats(out["similarity_combined"]).to_string(index=False))
    print("\nClosest peer"); print(out["similarity_closest_peer"][["view", "company_name", "closest", "second",
                                                                   "clearly_separated"]].to_string(index=False))
    print("\nChosen k:", out["docs/similarity_run_info"].set_index("parameter").value[["chosen_k", "chosen_silhouette"]].to_dict())


def main():
    out = analyse()
    write(out)
    report(out)
    print("\nOutput digest:", digest(out))
    if "--check-determinism" in sys.argv:
        print("\nDeterminism check: running the analysis a second time ...")
        again = analyse()
        same = digest(again) == digest(out)
        print(f"  [{'ok' if same else 'FAIL'}] two runs give identical outputs")
        if not same:
            raise SystemExit("determinism check failed")


if __name__ == "__main__":
    main()
