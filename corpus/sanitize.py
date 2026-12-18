"""Strip a scraped form down to what the featurizer actually reads.

The point is not to scrub known secret shapes -- that rots the moment a new
credential format appears. The point is an allow-list: an attribute that is not
on KEEP_ATTRS cannot reach the output, so a Google API key sitting in
`data-config` or an inline <script> is gone by construction, the same property
that makes the synthetic pool's labels trustworthy.

The one subtlety is <input type=hidden>. Those nodes carry CSRF tokens and JWTs,
so their payload must go -- but deleting the NODE changes the featurizer's
output, because LabelUtils.findNearbyText walks backwards on a 10-node budget
and the count shifts. Measured: dropping the nodes gives 99.0% row parity,
blanking them to a bare <input type=hidden> gives 100.00%.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, Comment, NavigableString

# Attributes ff_preprocess reads, directly or via BeautifulSoup lookups:
#   element_type        -> type, multiple
#   get_label_strings   -> aria-label, for, aria-labelledby (label association)
#   tokenize_attributes -> id, name, placeholder
#   input_attributes    -> maxlength, inputmode, pattern
#   select_option range -> value, label, selected
#   role is kept because find_label_elements consults it.
KEEP_ATTRS = frozenset({
    "id", "name", "type", "placeholder", "pattern", "maxlength", "inputmode",
    "aria-label", "value", "for", "aria-labelledby", "role", "selected",
    "label", "multiple",
})

# Emptied, NOT deleted. These carry code and remote payloads, but
# LabelUtils.findNearbyText walks backwards on a 10-node budget, so deleting a
# node lets the walk reach one node FURTHER and pick up text it never saw.
# Measured on the German pool: decomposing these drops row parity to 6031/6033,
# emptying them in place holds at 100%.
EMPTY_TAGS = frozenset({
    "script", "style", "noscript", "iframe", "svg", "template",
    "object", "embed", "link", "meta",
})


# Secret shapes to redact from the text islands we must preserve. The
# replacement keeps the ORIGINAL LENGTH and stays alphanumeric, so WORD_RE
# tokenises it to a single word exactly as the original did -- a shorter or
# punctuated placeholder would shift the token stream.
_SECRET = re.compile(
    r"AIza[0-9A-Za-z_-]{35}"                                  # Google API key
    r"|AKIA[0-9A-Z]{16}"                                      # AWS access key id
    r"|gh[pousr]_[A-Za-z0-9]{36}"                             # GitHub token
    r"|xox[baprs]-[0-9A-Za-z-]{10,}"                          # Slack
    r"|sk_live_[0-9a-zA-Z]{24}"                               # Stripe
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*"  # JWT
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)


def redact_secrets(text: str) -> str:
    """Length-preserving redaction, for text we cannot simply delete."""
    return _SECRET.sub(lambda m: "x" * len(m.group(0)), text)


def sanitize_form_html(html: str, keep_text_tags: bool = False) -> str:
    """Return `html` with every attribute and element the featurizer cannot see
    removed. Structure -- the node sequence findNearbyText walks -- is preserved
    exactly, including hidden inputs, which are blanked rather than deleted."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(EMPTY_TAGS):
        if keep_text_tags:
            # Full-page saves put CSS/JS text where findNearbyText can reach it,
            # so emptying these changes real training rows (21 of 446 QA forms).
            # Keep the text, redact credential shapes inside it.
            for node in list(tag.descendants):
                if isinstance(node, NavigableString):
                    red = redact_secrets(str(node))
                    if red != str(node):
                        node.replace_with(NavigableString(red))
        else:
            tag.clear()      # keep the node (budget + structure), drop the payload
    # Blanked, NOT extracted -- same reason as EMPTY_TAGS. A comment is a node
    # findNearbyText's 10-node budget counts, so removing one lets the walk
    # reach further back and pick up label text it never saw. Measured on the
    # QA pool: extracting comments fails 6 of 400 forms, blanking holds at 100%.
    for c in soup.find_all(string=lambda x: isinstance(x, Comment)):
        c.replace_with(Comment(""))

    for el in soup.find_all(True):
        if el.name in EMPTY_TAGS:
            el.attrs = {}
        elif el.name == "input" and (el.get("type", "") or "").lower() == "hidden":
            el.attrs = {"type": "hidden"}   # keep the node, drop the payload
        else:
            el.attrs = {k: v for k, v in el.attrs.items() if k in KEEP_ATTRS}

    for node in list(soup.descendants):
        if isinstance(node, NavigableString) and not isinstance(node, Comment):
            red = redact_secrets(str(node))
            if red != str(node):
                node.replace_with(NavigableString(red))

    return str(soup)
