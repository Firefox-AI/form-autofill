"""Shared Japanese field-level gates (used by cc_index_fetch.py GATE=japanese).

Field-level, not page-level: tested against each input's own label/name/id/
placeholder/autocomplete, so a page merely mentioning an address does not qualify.
Same design as polish_gates (that lifted address density 6.7% -> 84.1%).

Japanese gotchas:
  * Katakana アドレス is the loanword "address" but in practice means EMAIL or URL
    (メールアドレス). Only the kanji 住所 counts as a postal address. Never gate on
    bare アドレス.
  * No word boundaries in Japanese, so \b is useless -- substring matching is correct
    here, which also means decoys must be subtracted explicitly.
  * Many JP sites use romaji attribute names (zip/pref/addr01/yubin), so the ASCII
    alternatives are included.
  * FIELD_PHONETIC matches furigana name-reading fields (セイ/メイ/フリガナ/カナ).
    Firefox has NO storage slot for these (AddressRecord has only given/additional/
    family-name), so they must NOT be trained as given-name/family-name -- that would
    fill kanji into a kana field. Gate identifies them so the dataset builder can
    force them to 'other'.
"""
import re

FIELD_ADDR = re.compile(
    r"(郵便番号|〒|ゆうびん|ユウビン|"
    r"住所|ご住所|お届け先|配送先|請求先|所在地|"
    r"都道府県|道府県|県名|"
    r"市区町村|市区郡|市町村|区市町村|市区|郡市|"
    r"町名|番地|丁目|番号・建物名|"
    r"建物名|マンション|アパート|ビル名|部屋番号|方書|"
    r"yubin|yuubin|postal|postcode|zipcode|"
    r"todofuken|shikuchoson|banchi|tatemono|"
    r"\bzip\b|\bpref\b|\bprefecture\b|\baddr0?[123]\b)", re.I)

FIELD_NAME = re.compile(
    r"(氏名|お名前|名前|姓名|苗字|名字|"
    r"\bsei\b|\bmei\b|shimei|namae|myoji|"
    r"first\s*name|last\s*name)", re.I)

# Furigana / name-reading fields. Kept SEPARATE from FIELD_NAME: these are real
# autofill-adjacent fields that Firefox cannot fill, so they must land in 'other'.
FIELD_PHONETIC = re.compile(
    r"(フリガナ|ふりがな|振り仮名|振仮名|"
    r"カタカナ|ひらがな|"
    r"セイ(?!ネン)|メイ(?!ル)|"            # セイ/メイ but not 生年(セイネン)/メイル
    r"かな|カナ|"
    r"furigana|hurigana|katakana|hiragana|"
    r"\bkana\b|[_-]kana|kana[_-]|"
    r"ruby|yomi|phonetic)", re.I)

# アドレス used for email/website; 検索/パスワード/クーポン etc. are not autofill.
DECOY = re.compile(
    r"(メールアドレス|メール\s*アドレス|e-?mail|メアド|"
    r"ウェブサイト|ホームページ|サイトURL|\burl\b|"
    r"検索|パスワード|クーポン|プロモーション|"
    r"お問い合わせ内容|ご意見|ご要望|備考|数量|個数)", re.I)


def field_ctx(el, soup, get_label_strings):
    """Label + attribute text for one field (no separator normalization needed:
    Japanese has no word boundaries, and the ASCII alternates are matched with \b)."""
    return " ".join(get_label_strings(el, soup)) + " " + (el.get("name") or "") + " " + \
           (el.get("id") or "") + " " + (el.get("placeholder") or "") + " " + \
           (el.get("autocomplete") or "")


def has_address_field(soup, fillable_fields, get_label_strings):
    """True if some INPUT is itself a Japanese address field."""
    for el in fillable_fields(soup):
        ctx = field_ctx(el, soup, get_label_strings)
        if DECOY.search(ctx):
            continue
        if FIELD_ADDR.search(ctx):
            return True
    return False


def is_phonetic_field(el, soup, get_label_strings):
    """True if this input is a furigana / name-reading field."""
    ctx = field_ctx(el, soup, get_label_strings)
    return bool(FIELD_PHONETIC.search(ctx)) and not DECOY.search(ctx)
