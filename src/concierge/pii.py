"""Redact phone numbers, emails and names before text reaches logs, checkpoints or a model provider."""

import re

PHONE = re.compile(r"(?<![\w$])\+?\d(?:[\s().-]?\d){8,14}(?!\w)")  # 9-15 digits; prices and points are shorter
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CAP = r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+"
INTRO = re.compile(rf"\b(my name is|i'm|i am|this is|me llamo|mi nombre es|soy)\s+({_CAP}(?:\s{_CAP})?)", re.I)


def redact(text: str, known_names: list[str] = ()) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    for full in known_names:  # account holders' names, whole and by part
        for part in [full, *full.split()]:
            text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.I)
    return INTRO.sub(lambda m: f"{m.group(1)} [NAME]" if m.group(2)[0].isupper() else m.group(0), text)
