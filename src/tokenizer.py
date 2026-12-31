"""Tokenizer: turn a text into a list of lowercase words."""
import re

NAME = re.compile(r"\w+")
WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "what", "when", "where", "which", "why", "with",
    "you",
}


def tokenize(text: str) -> list[str]:
    """Return the words of a text, without the very common ones.

    A name such as max_model_len gives its parts and the full name.
    """
    tokens: list[str] = []
    for name in NAME.findall(text):
        parts = [part.lower() for part in WORD.findall(name)]
        if len(parts) > 1:
            parts.append(name.lower())
        tokens.extend(part for part in parts if part not in STOPWORDS)
    return tokens
