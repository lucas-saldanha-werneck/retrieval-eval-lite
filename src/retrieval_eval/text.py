"""Tokenizing helpers. Accents are stripped so 'configuração' and 'configuracao' match."""
import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(text))


def char_ngrams(text: str, n: int = 3) -> list[str]:
    out = []
    for word in tokens(text):
        padded = f"^{word}$"
        if len(padded) <= n:
            out.append(padded)
        else:
            out.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return out
