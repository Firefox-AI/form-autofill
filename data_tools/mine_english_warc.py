"""Mine English CC forms: ~3k with an address-like field + ~2k name-only (no address).

Adapted from mine_german_warc.py. English gate = full-page langdetect=='en'. Each
form is classified: 'address' (has a real address/postal INPUT) else 'name' (has a
real name INPUT and NO address). Dedup against the existing weak-mined forms
(data/cc_mined_2026/cc_forms_shard*.csv) + any saved CC_*.html, by sha1(inner)[:8].

WARC source:
  * LOCAL_WARC_DIR set -> scan *.warc.gz there (smoke test; no download)
  * else -> download step-sampled PREFIXES from <WDIR>/warc.paths.gz (CloudFront)

Usage: .venv/bin/python -I data_tools/mine_english_warc.py [tgt_addr] [tgt_name] [prefix_mb] [max_warcs]
Env: LOCAL_WARC_DIR, WARC_OFFSET, OUT_CSV, WDIR, PER_DOMAIN
"""
import sys, os, csv, gzip, subprocess, time, glob, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from warcio.archiveiterator import ArchiveIterator
from bs4 import BeautifulSoup
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
DetectorFactory.seed = 0
from gen.ccextract import clean_form_inner, form_hash, domain_of, load_existing_hashes, tld_of
from gen.htmlforms import fillable_count
from ff_preprocess import fillable_fields, get_label_strings
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name
from collections import Counter
import re as _re
csv.field_size_limit(10 ** 7)

_FT = load_field_types(os.path.join(HERE, "..", "dotraining.py"))
_ADDR_TYPES = {"postal-code","street-address","address-line1","address-line2","address-line3",
               "address-level1","address-level2","address-level3","address-housenumber"}
_NAME_TYPES = {"name","given-name","family-name","additional-name"}
_FIELD_ADDR = _re.compile(r"(\bpostal\s*code\b|postcode|\bzip\b|\bstreet\b|address-?line|"
                          r"address-?level|\bplz\b|postleitzahl|stra[sß]e|hausnummer)", _re.I)
# Distinctive name phrases only (NOT bare 'name' -> avoids username/filename/petname FPs).
_FIELD_NAME = _re.compile(r"\b(first|last|full|given|family|sur)[\s_-]*name\b|first-?name|last-?name|"
                          r"given-?name|family-?name|\byour\s+name\b|\bfull\s+name\b", _re.I)
def _norm(r):
    a = adjusted_field_name(r) if r else ""
    return a if a and a in _FT else ""
def _field_ctx(el, isoup):
    return " ".join(get_label_strings(el, isoup)) + " " + (el.get("name") or "") + " " + \
           (el.get("id") or "") + " " + (el.get("placeholder") or "") + " " + (el.get("autocomplete") or "")
def classify_form(isoup):
    """-> 'address' if any real address input; else 'name' if any real name input; else None."""
    has_addr = has_name = False
    for el in fillable_fields(isoup):
        rh = _norm(regex_hint(el, isoup)); ctx = _field_ctx(el, isoup)
        if rh in _ADDR_TYPES or _FIELD_ADDR.search(ctx):
            has_addr = True; break
        if rh in _NAME_TYPES or _FIELD_NAME.search(ctx):
            has_name = True
    if has_addr: return "address"
    return "name" if has_name else None

TGT_ADDR = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
TGT_NAME = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
PREFIX_MB = int(sys.argv[3]) if len(sys.argv) > 3 else 60
MAX_WARCS = int(sys.argv[4]) if len(sys.argv) > 4 else 300
PER_DOMAIN = int(os.environ.get("PER_DOMAIN", "6"))
WDIR = os.environ.get("WDIR", os.path.expanduser("~/crawl/2026-34"))
OUT = os.environ.get("OUT_CSV", os.path.join(HERE, "..", "data", "cc_english_2026", "english_forms.csv"))
LOCAL = os.environ.get("LOCAL_WARC_DIR", "")
# English name+address byte prefilter (lowercase ascii). Distinctive phrases keep it
# selective; precision comes from langdetect=='en' + per-field classify.
BYTE_HINTS = [b"address", b"postal", b"postcode", b" zip", b"first name", b"last name",
              b"full name", b"your name", b"given-name", b"family-name", b"firstname", b"lastname"]

seen = load_existing_hashes(
    html_globs=[os.path.join(HERE, "..", "data", "common_crawl", "CC_*.html")],
    csv_paths=[p for p in
               ([os.path.join(HERE, "..", "data", "cc_mined_2026", f"cc_forms_shard{i}.csv") for i in range(1, 6)] +
                [os.path.join(HERE, "..", "data", "cc_english_2026", "english_forms.csv")])
               if os.path.exists(p)])
print(f"{len(seen)} existing hashes (dedup set)", flush=True)

OFFSET = int(os.environ.get("WARC_OFFSET", "0"))
if LOCAL:
    warcs = sorted(glob.glob(os.path.join(LOCAL, "*.warc.gz")))[OFFSET:OFFSET + MAX_WARCS]
    print(f"LOCAL scan: {len(warcs)} WARCs from {LOCAL}", flush=True)
else:
    all_paths = gzip.open(os.path.join(WDIR, "warc.paths.gz"), "rt").read().split()
    step = max(1, len(all_paths) // (MAX_WARCS + OFFSET))
    warcs = all_paths[::step][OFFSET:OFFSET + MAX_WARCS]
    print(f"{len(warcs)} WARCs selected (offset {OFFSET}), {PREFIX_MB}MB prefixes", flush=True)

per_domain = Counter(); kept = Counter()   # kind -> count
fh = open(OUT, "w", newline="", encoding="utf-8"); w = csv.writer(fh)
w.writerow(["url", "domain", "tld", "num_fields", "form_hash", "kind", "warc", "form"])

def dl(path, dest):
    url = "https://data.commoncrawl.org/" + path
    for a in range(6):
        rc = subprocess.run(["curl", "-sS", "--max-time", "900", "-r", f"0-{PREFIX_MB*1024*1024-1}",
                             url, "-o", dest], capture_output=True).returncode
        if rc == 0 and os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            return True
        time.sleep(8 * (a + 1))
    return False

t0 = time.time(); scanned = 0; prefilt = 0
def done(): return kept["address"] >= TGT_ADDR and kept["name"] >= TGT_NAME
for wi, path in enumerate(warcs):
    if done(): break
    if LOCAL:
        dest = path
    else:
        dest = os.path.join(WDIR, "ecur.warc.gz")
        if os.path.exists(dest): os.remove(dest)
        if not dl(path, dest):
            print(f"[{wi+1}/{len(warcs)}] dl failed", flush=True); continue
    got = 0; ts = time.time()
    try:
        with open(dest, "rb") as stream:
            for rec in ArchiveIterator(stream):
                if rec.rec_type != "response": continue
                payload = rec.content_stream().read(); scanned += 1
                low = payload.lower()
                if b"<form" not in low or not any(h in low for h in BYTE_HINTS): continue
                prefilt += 1
                url = rec.rec_headers.get("WARC-Target-URI") or ""
                dom = domain_of(url)
                if per_domain[dom] >= PER_DOMAIN: continue
                soup = BeautifulSoup(payload, "lxml")
                try:
                    if detect(soup.get_text(" ", strip=True)[:3000]) != "en": continue
                except LangDetectException: continue
                for form in soup.find_all("form"):
                    inner = clean_form_inner(form)
                    if not inner or len(inner) > 50000: continue
                    h = form_hash(inner)
                    if h in seen: continue
                    isoup = BeautifulSoup(inner, "lxml")
                    n = fillable_count(isoup)
                    if not (3 <= n <= 25): continue
                    kind = classify_form(isoup)
                    if kind is None or kept[kind] >= (TGT_ADDR if kind == "address" else TGT_NAME):
                        continue
                    seen.add(h); per_domain[dom] += 1
                    w.writerow([url, dom, tld_of(url), n, h, kind, os.path.basename(path), inner])
                    kept[kind] += 1; got += 1
                    break
                if done(): break
    except Exception as e:
        print("  warc err", repr(e)[:80], flush=True)
    if not LOCAL and os.path.exists(dest): fh.flush(); os.remove(dest)
    else: fh.flush()
    print(f"[{wi+1}/{len(warcs)}] +{got} addr={kept['address']} name={kept['name']} | "
          f"scan {time.time()-ts:.0f}s pages {scanned} prefilt {prefilt} | {time.time()-t0:.0f}s", flush=True)
fh.close()
print(f"\nDONE: address={kept['address']} name={kept['name']} -> {OUT}  ({time.time()-t0:.0f}s)")
print("distinct domains:", len(per_domain))
