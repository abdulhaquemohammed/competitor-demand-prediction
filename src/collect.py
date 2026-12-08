"""
Task 2: Data Collection
Takes one snapshot of open job postings for OpenAI, Anthropic, Databricks and NVIDIA
from their public job-board feeds (approved in Task 1) and saves them to
data/raw/{company}/{YYYY-MM-DD}.json

Network errors (connection reset, timeout) are retried at most 3 times per request
with a 30s then 60s wait. A real robots.txt disallow or a 4xx is never retried.
HTTP 429 (rate limited): the collector waits as long as the Retry-After header asks (or 10
minutes if there is none) and retries ONCE per host per run. A second 429, or a Retry-After
longer than 30 minutes, stops that company for this run. A 429 on robots.txt is treated the same
way: it is never read as "no robots.txt". Requests to Workday (NVIDIA) are spaced 5 seconds apart.
This is a bounded retry, not a retry loop, and nothing tries to get around a block (Task 1).

NVIDIA is FROZEN at its 16 Nov snapshot (constant FROZEN below). Its careers site has answered
every request with a bot-check page (HTTP 429) since 20 Nov, also after the polite fix of 8 Dec,
so the collector no longer contacts it at all: it logs the skip and moves on. The skip is a
decision, not a failure, so it does not make the run exit non-zero.

After each company is saved, the snapshot is compared with that company's previous one
(src/snapshot_check.py). An identical snapshot (same jobs, same fields) is flagged as stale in
docs/snapshot_checks.csv, trends.py leaves it out, and the run exits non-zero.

Run:  python src/collect.py            (all companies)
      python src/collect.py openai     (one company)
"""
import csv
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import requests

import snapshot_check

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOG = ROOT / "docs" / "collection_log.csv"
UA = "CadetX-student-project"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
NOW = datetime.now(timezone.utc).isoformat(timespec="seconds")

MIN_GAP = 1.0                 # seconds between any two requests
HOST_GAP = {"nvidia.wd5.myworkdayjobs.com": 5.0}   # slower for Workday, which rate-limited the 1s pace
WAIT_429 = 600                # seconds to wait after a 429 without Retry-After
MAX_WAIT_429 = 1800           # a longer Retry-After stops the company instead of waiting
MAX_ATTEMPTS = 3              # per request, network errors only
BACKOFF = (30, 60, 120)       # wait before attempt 2, 3 (120 only if MAX_ATTEMPTS is raised)
TIMEOUT = 60
WD_TIMEOUT = 120              # Workday is slow to answer large searches

session = requests.Session()
session.headers.update({"User-Agent": UA, "Accept": "application/json"})


class Skipped(Exception):
    """Company not collected this run for a known reason (disallowed, unreachable, 429)."""
    def __init__(self, note, failure=True):
        super().__init__(note)
        self.failure = failure   # False only for a real robots.txt disallow


class RateLimited(Exception):
    """HTTP 429: stop this company for this run, never retry."""


_last = [0.0]
_retried_429 = set()          # hosts that already had their one 429 retry this run


def retry_after(r):
    """Seconds asked for by a Retry-After header (delay or HTTP date), or None."""
    v = (r.headers.get("Retry-After") or "").strip()
    if not v:
        return None
    if v.isdigit():
        return int(v)
    try:
        from email.utils import parsedate_to_datetime
        return max(0, int((parsedate_to_datetime(v) - datetime.now(timezone.utc)).total_seconds()))
    except (TypeError, ValueError):
        return None


def fetch(method, url, timeout=TIMEOUT, **kw):
    """One HTTP request with a gap to the previous one (1s, 5s for Workday) and bounded retries.
    Retries ConnectionError/Timeout up to MAX_ATTEMPTS, and a 429 at most once per host per run.
    Returns the response (any status except 429)."""
    host = urlparse(url).netloc
    attempt = 0
    while True:
        attempt += 1
        wait = HOST_GAP.get(host, MIN_GAP) - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = session.request(method, url, timeout=timeout, **kw)
        except (requests.ConnectionError, requests.Timeout) as e:
            _last[0] = time.monotonic()
            if attempt >= MAX_ATTEMPTS:
                raise
            pause = BACKOFF[attempt - 1]
            print(f"    {e.__class__.__name__} on {urlparse(url).netloc}, attempt {attempt}/{MAX_ATTEMPTS}, "
                  f"retrying in {pause}s", flush=True)
            time.sleep(pause)
            continue
        _last[0] = time.monotonic()
        if r.status_code == 429:
            ra = retry_after(r)
            where = f"HTTP 429 from {host} on {urlparse(url).path or '/'} " \
                    f"(Retry-After: {ra if ra is not None else 'none'})"
            if host in _retried_429 or (ra is not None and ra > MAX_WAIT_429):
                raise RateLimited(where)
            pause = WAIT_429 if ra is None else max(ra, 1)
            _retried_429.add(host)
            print(f"    {where}; waiting {pause}s, then one retry", flush=True)
            time.sleep(pause)
            attempt -= 1             # the 429 retry does not use up a network-error attempt
            continue
        return r

# ---------------------------------------------------------------- legal checks

def robots_allowed(url):
    """Check robots.txt before every fetch. Returns (allowed, note).
    A 429 raises RateLimited from fetch(), so the company is stopped: a rate-limited robots.txt
    is never treated as 'unavailable, no restrictions' (the 16 Nov run did that, before this fix)."""
    p = urlparse(url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        r = fetch("GET", robots_url, timeout=20, headers={"Accept": "text/plain, */*"})
    except requests.RequestException as e:
        return False, (f"robots.txt unreachable ({e.__class__.__name__} after {MAX_ATTEMPTS} attempts), "
                       "not fetching")
    if 400 <= r.status_code < 500 and r.status_code != 429:
        # RFC 9309: 4xx (unavailable) means no restrictions apply
        return True, f"robots.txt HTTP {r.status_code}: unavailable, no restrictions (RFC 9309)"
    if r.status_code >= 500:
        # RFC 9309: 5xx (unreachable) means assume complete disallow
        return False, f"robots.txt HTTP {r.status_code}: server error, assume disallowed"
    rp = robotparser.RobotFileParser()
    rp.parse(r.text.splitlines())
    ok = rp.can_fetch(UA, url)
    return ok, f"robots.txt HTTP 200: {'allowed' if ok else 'DISALLOWED'} for {p.path}"


def log_check(company, url, allowed, note, n_jobs=""):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "company", "url", "robots_allowed", "note", "jobs_collected"])
        w.writerow([NOW, company, url, allowed, note, n_jobs])

# ---------------------------------------------------------------- personal data

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# "Recruiter: Jane Smith" style lines (names after a hiring-contact label)
NAME = re.compile(r"(?i:\b(recruiter|recruiting contact|talent partner|sourcer|hiring manager|point of contact))(\s*[:\-\u2013]\s*)[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?")
PHONE = re.compile(r"(?<![\w=/&?.-])(?:\+\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)")

def redact(text):
    """Remove emails and phone numbers so no personal contact data is ever stored."""
    if not text:
        return text
    text = EMAIL.sub("[EMAIL_REMOVED]", text)
    text = NAME.sub(r"\1\2[NAME_REMOVED]", text)
    return PHONE.sub("[PHONE_REMOVED]", text)

# ---------------------------------------------------------------- record builder

def record(**kw):
    """One row in the brief's schema (required fields first, then recommended)."""
    base = dict(job_id=None, company_name=None, job_title=None, job_description=None,
                posting_date=None, location=None, job_url=None,
                employment_type=None, department=None, workplace_type=None,
                salary_range=None, salary_min=None, salary_max=None, salary_currency=None,
                updated_at=None, scraped_date=TODAY, source=None)
    base.update(kw)
    base["job_description"] = redact(base["job_description"])
    return base

# ---------------------------------------------------------------- sources

def get_json(url, method="GET", timeout=TIMEOUT, **kw):
    r = fetch(method, url, timeout=timeout, **kw)
    r.raise_for_status()      # other 4xx/5xx: fail, no retry
    return r.json()


def check_robots(company, url):
    """Log the robots.txt check; raise Skipped with the real reason if we may not fetch."""
    ok, note = robots_allowed(url)
    if not ok:
        log_check(company, url, ok, note)
        raise Skipped(note, failure="DISALLOWED" not in note)
    return note


def ashby(company, board):
    url = f"https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true"
    note = check_robots(company, url)
    jobs = get_json(url)["jobs"]
    out = []
    for j in jobs:
        if not j.get("isListed", True):
            continue  # only collect publicly listed roles
        comp = j.get("compensation") or {}
        smin = smax = cur = None
        for tier in comp.get("compensationTiers", []):
            for c in tier.get("components", []):
                if c.get("compensationType") == "Salary" and c.get("minValue"):
                    smin, smax, cur = c["minValue"], c.get("maxValue"), c.get("currencyCode")
                    break
            if smin:
                break
        out.append(record(
            job_id=j["id"], company_name=company, job_title=j["title"],
            job_description=j.get("descriptionPlain"), posting_date=j.get("publishedAt"),
            location=j.get("location"), job_url=j.get("jobUrl"),
            employment_type=j.get("employmentType"), department=j.get("department"),
            workplace_type=j.get("workplaceType"),
            salary_range=comp.get("scrapeableCompensationSalarySummary"),
            salary_min=smin, salary_max=smax, salary_currency=cur, source="ashby"))
    log_check(company, url, True, note, len(out))
    return out


TAG = re.compile(r"<[^>]+>")

def greenhouse(company, board):
    url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true"
    note = check_robots(company, url)
    jobs = get_json(url)["jobs"]
    out = []
    for j in jobs:
        # Greenhouse returns HTML that is itself HTML-escaped: unescape, then keep the
        # HTML (full cleaning is Task 3), but also store a plain-text version.
        raw_html = html.unescape(j.get("content") or "")
        plain = re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", raw_html))).strip()
        depts = [d["name"] for d in j.get("departments", [])]
        out.append(record(
            job_id=str(j["id"]), company_name=company, job_title=j["title"],
            job_description=plain, posting_date=j.get("first_published"),
            location=(j.get("location") or {}).get("name"), job_url=j.get("absolute_url"),
            department="; ".join(depts) or None, updated_at=j.get("updated_at"),
            source="greenhouse"))
    log_check(company, url, True, note, len(out))
    return out


WD_BASE = "https://nvidia.wd5.myworkdayjobs.com"
WD_SITE = "/wday/cxs/nvidia/NVIDIAExternalCareerSite"

def workday_nvidia(company="NVIDIA"):
    list_url = WD_BASE + WD_SITE + "/jobs"
    note = check_robots(company, list_url)

    # 1) list every open role (20 per page).
    # Workday caps any one search at 2000 results and then loops back to page 1,
    # so search one job family at a time (each family is under 2000) and stop
    # at that family's count. De-duplicate by job ID.
    # Each page is its own request with its own retries, so one slow page no longer
    # fails the whole company. A page that still fails after 3 attempts makes the list
    # incomplete; saving it would mark those jobs as closed, so the company fails instead.
    def search(facets, offset):
        return get_json(list_url, method="POST", timeout=WD_TIMEOUT,
                        json={"appliedFacets": facets, "limit": 20, "offset": offset, "searchText": ""})

    first = search({}, 0)
    families = next(f["values"] for f in first["facets"] if f["facetParameter"] == "jobFamilyGroup")
    listing, skipped, failed_pages = {}, 0, []
    for fam in families:
        n = min(fam["count"], 2000)
        for offset in range(0, n, 20):
            try:
                page = search({"jobFamilyGroup": [fam["id"]]}, offset)
            except requests.RequestException as e:
                failed_pages.append(f"{fam['descriptor']}@{offset}")
                print(f"    list page {fam['descriptor']} offset {offset} failed: {e.__class__.__name__}")
                continue
            for p in page.get("jobPostings", []):
                if not p.get("title") or not p.get("externalPath"):
                    skipped += 1  # Workday occasionally returns incomplete entries
                    continue
                jid = (p.get("bulletFields") or [p["externalPath"].rsplit("_", 1)[-1]])[0]
                p["_family"] = fam["descriptor"]
                listing[jid] = p
    total_reported = sum(f["count"] for f in families)
    if failed_pages:
        raise RuntimeError(f"{len(failed_pages)} list pages failed after {MAX_ATTEMPTS} attempts "
                           f"({', '.join(failed_pages[:5])}); incomplete list not saved")

    # 2) fetch the description page only for job IDs we have not seen before
    cache_dir = RAW / "nvidia" / "details"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, fetched = [], 0
    for jid, p in listing.items():
        cache = cache_dir / f"{jid}.json"
        if cache.exists():
            info = json.loads(cache.read_text())
        else:
            try:
                info = get_json(WD_BASE + WD_SITE + p["externalPath"], timeout=WD_TIMEOUT)["jobPostingInfo"]
            except requests.RequestException:
                info = {}  # skip description this time, retried next snapshot
            else:
                info["jobDescription"] = redact(info.get("jobDescription"))
                cache.write_text(json.dumps(info))
            fetched += 1
        desc_html = info.get("jobDescription") or ""
        plain = re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", desc_html))).strip() or None
        out.append(record(
            job_id=jid, company_name=company, job_title=p["title"], job_description=plain,
            posting_date=info.get("startDate"), location=p.get("locationsText"),
            job_url=info.get("externalUrl") or f"{WD_BASE}/NVIDIAExternalCareerSite{p['externalPath']}",
            employment_type=info.get("timeType"), department=p["_family"], source="workday"))
    log_check(company, list_url, True,
              note + f"; Workday reported {total_reported}; {fetched} new detail pages; "
                     f"{skipped} incomplete list entries skipped", len(out))
    return out


# Companies that are no longer contacted, with the reason written to docs/collection_log.csv.
# Remove an entry only with explicit permission from the site (Task 1); never work around a block.
FROZEN = {
    "nvidia": "blocked by bot check since 19 Nov (timeout on 19 Nov, HTTP 429 bot-check page from 20 Nov); "
              "frozen at 16 Nov",
}

COMPANIES = {
    "openai":     lambda: ashby("OpenAI", "openai"),
    "anthropic":  lambda: greenhouse("Anthropic", "anthropic"),
    "databricks": lambda: greenhouse("Databricks", "databricks"),
    "nvidia":     lambda: workday_nvidia(),
}

# ---------------------------------------------------------------- main

def main(names):
    failed, saved = [], []
    for name in names:
        if name in FROZEN:
            print(f"[{name}] skipped (frozen): {FROZEN[name]}")
            log_check(name, "-", "-", f"skipped (frozen): {FROZEN[name]}")
            continue
        try:
            rows = COMPANIES[name]()
        except Skipped as e:
            print(f"[{name}] skipped: {e}")
            if e.failure:
                failed.append(name)
            continue
        except RateLimited as e:
            print(f"[{name}] stopped for this run: {e}")
            host = str(e).split(" from ")[-1].split(" ")[0]
            log_check(name, "-", "-", f"stopped: {e}; {'after one retry' if host in _retried_429 else 'not retried'}")
            failed.append(name)
            continue
        except Exception as e:
            # one company failing must not stop the others; no retry loop (Task 1, 3.5)
            print(f"[{name}] FAILED: {e.__class__.__name__}: {e}")
            log_check(name, "-", "-", f"failed: {e.__class__.__name__}: {e}")
            failed.append(name)
            continue
        path = RAW / name / f"{TODAY}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"[{name}] {len(rows)} postings -> {path.relative_to(ROOT)}")
        saved.append(name)

    # stale-snapshot check against each company's previous snapshot
    table = snapshot_check.write()
    today = table[(table.snapshot_date == TODAY) & table.company.isin(saved)]
    for r in today.itertuples():
        if r.status == "identical":
            print(f"[{r.company}] STALE SNAPSHOT: identical to the previous one (same {r.jobs} jobs, no field "
                  "changed). Flagged in docs/snapshot_checks.csv; trends.py will leave it out.")
            log_check(r.company, "-", "-", "flagged: snapshot identical to the previous one (stale)", r.jobs)
            failed.append(r.company)
        elif r.status == "unchanged_set":
            print(f"[{r.company}] note: no job opened or closed since the previous snapshot, "
                  f"but {r.changed_records} records changed (live feed); kept")
    return failed


if __name__ == "__main__":
    failed = main(sys.argv[1:] or list(COMPANIES))
    sys.exit(1 if failed else 0)  # non-zero so the scheduler shows the failure
