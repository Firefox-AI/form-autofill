"""Shared Polish field-level gates (used by mine_polish_warc.py and cc_index_fetch.py).

Field-level, not page-level: the test is run against each input's own label/name/id/
placeholder/autocomplete, so a page merely *mentioning* an address does not qualify.
This is what separates the high-density address pool (German's equivalent ran 83%
address density) from the loose keyword pool (~7%).

Polish gotcha: bare "adres" is NOT address evidence -- "Adres e-mail" and "Adres strony
internetowej" (WordPress comment forms) dominate the corpus, so it is excluded here.
"""
import re

# Underscores and digits are word chars, so \b fails on real attribute names like
# imie_odbiorcy / nazwisko2 / adres_miasto. Normalize them to spaces first.
_SEP = re.compile(r"[_\d]+")

FIELD_ADDR = re.compile(
    r"(kod\s*poczt|kod[-]?pocztowy|\bulica\b|\bul\.|\bulic[ay]\b|"
    r"nr\s*domu|numer\s*domu|nr\s*lokalu|numer\s*lokalu|\bmieszkani|"
    r"\bmiasto\b|miejscowo|wojew[oó]dztw|"
    r"adres\s*(dostaw|zamieszkan|korespondenc|wysy[łl]k|rozliczenio)|"
    r"\bpostal\s*code\b|\bzip\b)", re.I)

FIELD_NAME = re.compile(
    r"(\bimi[eę]\b|\bnazwisko\b|imi[eę]\s*i\s*nazwisko|"
    r"\bfirst\s*name\b|\blast\s*name\b)", re.I)

# 'adres' used for email/website; typical of comment / login / newsletter forms.
DECOY = re.compile(r"(adres\s*(e-?mail|strony|www|url)|strony\s*internetowej|"
                   r"\bwitryna\b|\bkomentarz\b)", re.I)


def field_ctx(el, soup, get_label_strings):
    """Normalized label+attribute text for one field."""
    raw = " ".join(get_label_strings(el, soup)) + " " + (el.get("name") or "") + " " + \
          (el.get("id") or "") + " " + (el.get("placeholder") or "") + " " + \
          (el.get("autocomplete") or "")
    return _SEP.sub(" ", raw)


def has_address_field(soup, fillable_fields, get_label_strings):
    """True if some INPUT is itself an address field (not just a page mentioning one)."""
    return any(FIELD_ADDR.search(field_ctx(el, soup, get_label_strings))
               for el in fillable_fields(soup))
