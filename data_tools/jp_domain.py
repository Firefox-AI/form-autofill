"""Registrable-domain extraction for .jp (no tldextract dependency).

WHY THIS EXISTS: capping mined candidates per HOST does not limit a hosting
PLATFORM. shop-pro.jp runs thousands of shops as subdomains (hyke.shop-pro.jp,
keyster.shop-pro.jp, ...), so a per-host cap of 8 let one platform reach 90% of
the general pool. Cap on the registrable domain instead.

.jp has a deep suffix list: generic 2nd-levels (co/ne/or/ac/go/ad/ed/gr/lg) plus
geographic ones where the registrable name sits at the 3rd level
(www.city.izu.shizuoka.jp -> city.izu.shizuoka.jp is itself under a geographic
suffix shizuoka.jp). Handled with the common cases rather than the full PSL.
"""
import urllib.parse

JP_2ND = {"co", "ne", "or", "ac", "go", "ad", "ed", "gr", "lg"}
# the 47 prefectures + metro designations used in geographic .jp suffixes
JP_GEO = {"hokkaido","aomori","iwate","miyagi","akita","yamagata","fukushima","ibaraki",
          "tochigi","gunma","saitama","chiba","tokyo","kanagawa","niigata","toyama",
          "ishikawa","fukui","yamanashi","nagano","gifu","shizuoka","aichi","mie","shiga",
          "kyoto","osaka","hyogo","nara","wakayama","tottori","shimane","okayama",
          "hiroshima","yamaguchi","tokushima","kagawa","ehime","kochi","fukuoka","saga",
          "nagasaki","kumamoto","oita","miyazaki","kagoshima","okinawa","sapporo","sendai",
          "yokohama","kawasaki","nagoya","kobe","kitakyushu"}


def host_of(url):
    h = urllib.parse.urlsplit(url).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def registrable(url_or_host):
    """Best-effort registrable domain, so one hosting platform counts once."""
    h = url_or_host if "/" not in url_or_host else host_of(url_or_host)
    h = h.split(":")[0]
    h = h[4:] if h.startswith("www.") else h
    p = [x for x in h.split(".") if x]
    if len(p) < 2:
        return h
    if p[-1] != "jp":
        return ".".join(p[-2:])
    # .jp
    if len(p) >= 3 and p[-2] in JP_2ND:          # foo.co.jp
        return ".".join(p[-3:])
    if len(p) >= 3 and p[-2] in JP_GEO:
        # PSL treats *.<prefecture>.jp as the suffix, so izu.shizuoka.jp is a SUFFIX and
        # city.izu.shizuoka.jp is the registrable name -> take 4 labels when present.
        return ".".join(p[-4:]) if len(p) >= 4 else ".".join(p[-3:])
    return ".".join(p[-2:])                      # foo.jp  (shop-pro.jp for *.shop-pro.jp)
