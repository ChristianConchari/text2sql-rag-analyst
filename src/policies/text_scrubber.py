"""Replaces e-mails, Chilean RUTs and phone numbers inside free text with a placeholder.

The patterns are deliberately strict, because the same columns hold order codes, product codes, amounts and
quantities. Known misses: a RUT without hyphen and without the "RUT" label, an undotted RUT with a wrong check
digit and no label, a landline without a phone label, and a 9-digit mobile that opens the text or follows a code
word (in the data those are product codes). Names and addresses are not detected.
"""
from __future__ import annotations

import re

EMAIL_PLACEHOLDER = "[CORREO OMITIDO]"
RUT_PLACEHOLDER = "[RUT OMITIDO]"
PHONE_PLACEHOLDER = "[TELÉFONO OMITIDO]"

# Cheap RE2 pre-filter: every match of the patterns below has an "@" or at least 7 digits close together.
MAY_CONTAIN_PERSONAL_DATA = r"@|(\d\D{0,5}){6}\d"

# First form: spaces or a comma around "@" and the dots, only for addresses ending in cl / com. Second: anything glued
# to "@" and a word, because many addresses in the data are cut off before the ending.
_EMAIL = re.compile(
    r"(?i)[\w.%+-]+(?: ?@ ?[\w-]+(?:(?: ?\. ?|,)[\w-]+)*?(?: ?\. ?|,)(?:cl|com)\b"
    r"|@[^\W\d_][\w-]+(?:\.[\w-]+)*)")
_DOTTED_RUT = re.compile(r"(?<![\w.])\d{1,2}\.\d{3}\.\d{3}\s?[-–]\s?[\dkK](?!\w)")
_LABELLED_RUT = re.compile(r"(?i)(\br\.?u\.?[tn]\b\.?[\s:.°º#]*)\d{1,2}\.?\d{3}\.?\d{3}\s?[-–]?\s?[\dk](?!\w)")
# Without dots or label it looks like many codes, so the check digit must be right.
_PLAIN_RUT = re.compile(r"(?<![\w.\-/])(\d{7,8})-([\dkK])(?![\w\-/]|\.\d)")
_LABELLED_PHONE = re.compile(
    r"(?i)(\b(?:tel[eé]fonos?|fonos?|tel|celular(?:es)?|cel|m[oó]vil(?:es)?|contacto|whatsapp|wsp)\b"
    r"(?:\s*(?:de\s+)?contacto)?(?:[\s:;.°º#/(\-]|n[°º]|fax)*)"
    r"\+?\(?\d(?:[ ()+./\-–]{0,3}\d){6,}")
_INTERNATIONAL_PHONE = re.compile(r"\+ ?56(?:[ ().\-]{0,2}\d){8,10}(?!\d)")
_SPACED_MOBILE = re.compile(r"(?<![\w.\-/,$+])(?:56[ \-]?)?9[ .\-]\d{4}[ .\-]?\d{4}(?![\w\-/]|[.,]\d)")
_BARE_MOBILE = re.compile(r"(?<![\w.\-/,$+])(?:56)?9\d{8}(?![\w\-]|[.,]\d)")
_BEFORE_A_CODE = re.compile(r"(?i)(?:\b(?:c[oó]d(?:igo)?|sku|id|ref|modelo|serie|parte|[ií]tem|folio|oc)\b|\$)[\s.:#°º]*$")


def _check_digit(body: str) -> str:
    """The modulo-11 check digit of a RUT."""
    total = sum(int(digit) * (2 + i % 6) for i, digit in enumerate(reversed(body)))
    value = 11 - total % 11
    return {11: "0", 10: "K"}.get(value, str(value))


def _plain_rut(match: re.Match) -> str:
    return RUT_PLACEHOLDER if _check_digit(match[1]) == match[2].upper() else match[0]


def _bare_mobile(match: re.Match) -> str:
    before = match.string[:match.start()]
    is_code = not before.strip() or _BEFORE_A_CODE.search(before)
    return match[0] if is_code else PHONE_PLACEHOLDER


def scrub(text: str) -> str:
    """`text` with every detected e-mail, RUT and phone number replaced."""
    if "@" in text:   # the e-mail pattern is by far the slowest on long text, e.g. URLs
        text = _EMAIL.sub(EMAIL_PLACEHOLDER, text)
    text = _DOTTED_RUT.sub(RUT_PLACEHOLDER, text)
    text = _LABELLED_RUT.sub(lambda m: m[1] + RUT_PLACEHOLDER, text)
    text = _PLAIN_RUT.sub(_plain_rut, text)
    text = _LABELLED_PHONE.sub(lambda m: m[1] + PHONE_PLACEHOLDER, text)
    text = _INTERNATIONAL_PHONE.sub(PHONE_PLACEHOLDER, text)
    text = _SPACED_MOBILE.sub(PHONE_PLACEHOLDER, text)
    return _BARE_MOBILE.sub(_bare_mobile, text)
