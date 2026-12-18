"""Query the Common Crawl columnar (Parquet) index for candidate pages, by
language and/or TLD, writing their exact WARC record locations.

Anonymous + free: the index parquet file list is published at
<crawl>/cc-index-table.paths.gz and the files are served over HTTPS from
data.commoncrawl.org (no AWS creds, no requester-pays). DuckDB reads them with
predicate pushdown; CloudFront 503-throttles bursts, so threads are capped and
HTTP retries/backoff are on.

Output: /tmp/cc_warc/index_candidates.csv (warc_filename, offset, length, url,
content_languages) -> feed to cc_index_fetch.py.

Usage: .venv/bin/python -I data_tools/cc_index_query.py <crawl> <lang_iso3> [max] [tlds]
  e.g. cc_index_query.py CC-MAIN-2024-33 deu 5000 de,at,ch
"""
import sys, os, gzip, subprocess, csv
import duckdb

CRAWL = sys.argv[1] if len(sys.argv) > 1 else "CC-MAIN-2024-33"
LANG = sys.argv[2] if len(sys.argv) > 2 else "deu"       # ISO-639-3 as stored in the index
MAXN = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
TLDS = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ()
WDIR = "/tmp/cc_warc"
os.makedirs(WDIR, exist_ok=True)

# 1) fetch the published parquet file list for this crawl
paths_gz = os.path.join(WDIR, f"{CRAWL}-index.paths.gz")
if not os.path.exists(paths_gz):
    subprocess.run(["curl", "-sS", "--retry", "6", "--retry-delay", "5", "--max-time", "60",
                    f"https://data.commoncrawl.org/crawl-data/{CRAWL}/cc-index-table.paths.gz",
                    "-o", paths_gz], check=True)
urls = ["https://data.commoncrawl.org/" + l.strip()
        for l in gzip.open(paths_gz, "rt") if "subset=warc/" in l]
print(f"{CRAWL}: {len(urls)} index parquet files", flush=True)

# 2) query with pushdown; CloudFront-friendly settings
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
for s in ["SET threads=2;", "SET http_retries=10;", "SET http_retry_wait_ms=2000;",
          "SET http_retry_backoff=2;", "SET http_keep_alive=true;"]:
    try:
        con.execute(s)
    except Exception:
        pass

where = ["content_mime_type='text/html'", "fetch_status=200",
         f"contains(content_languages, '{LANG}')"]
if TLDS:
    where.append("url_host_tld IN (" + ",".join(f"'{t}'" for t in TLDS) + ")")
# Bias toward address/checkout FORM pages (a plain language query returns mostly
# blogs/articles). Cheap parquet string-contains, not the expensive CDX regex.
# Env URL_HINTS overrides; covers several languages' checkout/contact words.
URL_HINTS = os.environ.get("URL_HINTS", "").split(",") if os.environ.get("URL_HINTS") else [
    "checkout", "kasse", "warenkorb", "bestell", "kontakt", "anmeld", "register",
    "konto", "account", "address", "adresse", "shipping", "versand", "lieferung"]
if URL_HINTS:
    ors = " OR ".join(f"contains(url, '{h}')" for h in URL_HINTS)
    where.append(f"({ors})")
# PER_FILE: the index is sorted by SURT url (i.e. clustered by DOMAIN), so a plain
# "LIMIT MAXN" over the whole file list early-exits inside the first few parquet
# files and returns a narrow alphabetical slice of domains. Measured on Japanese:
# 150,000 rows held only 3,906 distinct domains, 28% of them one hosted-shop
# platform -- and with PER_DOMAIN=3 at fetch time that caps the yield at 8,130
# usable pages (98% of fetches wasted). Sampling a slice from EVERY parquet file
# spreads the draw across the whole alphabet instead.
# SURT_PREFIXES: the index is sorted by url_surtkey, so for a single-TLD query every
# matching row lives in one contiguous block and a plain LIMIT truncates it
# alphabetically. Measured on Japanese: 150k rows covered a-s only, 's' held 41% of
# domains and t/u/v/x/y/z were nearly absent. Splitting the draw into surtkey prefix
# buckets ("jp,a", "jp,b", ...) samples the WHOLE block. Row-group stats on the sort
# key prune each bucket cheaply.
# NOTE: separator is ';' not ',' -- surtkeys CONTAIN commas ("jp,co,rakuten)/...").
SURT_PREFIXES = os.environ.get("SURT_PREFIXES", "")
PER_FILE = int(os.environ.get("PER_FILE", "0"))
sel = """SELECT warc_filename, warc_record_offset AS roff, warc_record_length AS rlen,
                url, content_languages"""
if PER_FILE:
    from concurrent.futures import ThreadPoolExecutor
    import threading
    _lock = threading.Lock()
    rows = []
    def one(u):
        c = duckdb.connect()
        c.execute("INSTALL httpfs; LOAD httpfs;")
        for st in ["SET threads=1;", "SET http_retries=10;", "SET http_retry_wait_ms=2000;",
                   "SET http_retry_backoff=2;", "SET http_keep_alive=true;"]:
            try: c.execute(st)
            except Exception: pass
        try:
            r = c.execute(f"{sel} FROM read_parquet(?) WHERE {' AND '.join(where)} "
                          f"LIMIT {PER_FILE}", [[u]]).fetchall()
        except Exception as e:
            print(f"  file failed: {repr(e)[:70]}", flush=True); return
        with _lock:
            rows.extend(r)
            if len(rows) % 5000 < PER_FILE:
                print(f"  {len(rows)} rows from {len(urls)} files ...", flush=True)
    print(f"per-file sampling: {PER_FILE} rows x {len(urls)} files", flush=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("QWORKERS", "4"))) as ex:
        list(ex.map(one, urls))
    rows = rows[:MAXN]
elif SURT_PREFIXES:
    from concurrent.futures import ThreadPoolExecutor
    import threading
    pref = [x for x in SURT_PREFIXES.split(";") if x]
    per = max(MAXN // max(len(pref), 1), 1)
    _lock = threading.Lock(); rows = []
    def one(px):
        c = duckdb.connect(); c.execute("INSTALL httpfs; LOAD httpfs;")
        for st in ["SET threads=1;", "SET http_retries=10;", "SET http_retry_wait_ms=3000;",
                   "SET http_retry_backoff=2;", "SET http_keep_alive=true;"]:
            try: c.execute(st)
            except Exception: pass
        w2 = where + [f"starts_with(url_surtkey, '{px}')"]
        try:
            r = c.execute(f"{sel} FROM read_parquet(?) WHERE {' AND '.join(w2)} LIMIT {per}",
                          [urls]).fetchall()
        except Exception as e:
            print(f"  prefix {px!r} failed: {repr(e)[:60]}", flush=True); return
        with _lock:
            rows.extend(r); print(f"  {px!r}: {len(r)} rows (total {len(rows)})", flush=True)
    print(f"surtkey-prefix sampling: {len(pref)} buckets x {per} rows", flush=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("QWORKERS", "2"))) as ex:
        list(ex.map(one, pref))
    rows = rows[:MAXN]
else:
    q = f"{sel} FROM read_parquet(?) WHERE {' AND '.join(where)} LIMIT {MAXN}"
    print("querying index (CloudFront throttles -> can take minutes) ...", flush=True)
    rows = con.execute(q, [urls]).fetchall()

out = os.path.join(WDIR, "index_candidates.csv")
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["warc_filename", "offset", "length", "url", "content_languages"])
    w.writerows(rows)
print(f"wrote {len(rows)} candidate records -> {out}", flush=True)
