"""Deterministic high-entropy synthetic prompt generator and uniqueness checks.

Prompts are generated from a deterministic vocabulary and per-run seed material so
every timed repetition is textually distinct (defeating prefix caching) while
remaining reproducible. Uniqueness is verified with word n-gram overlap and hashes.
"""
from __future__ import annotations

import hashlib
import random
from typing import Callable, Iterable


def build_vocab(seed: int = 42, vocab_size: int = 4096, word_length: int = 8,
                alphabet: str = "abcdefghijklmnopqrstuvwxyz") -> list[str]:
    """Deterministically generate a unique synthetic word vocabulary."""
    rng = random.Random(int(seed))
    vocab: list[str] = []
    seen: set[str] = set()
    while len(vocab) < vocab_size:
        word = "".join(rng.choice(alphabet) for _ in range(word_length))
        if word not in seen:
            seen.add(word)
            vocab.append(word)
    return vocab


def _derive_seed(master_seed: int, seed_material: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{master_seed}|{seed_material}|{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class PromptGenerator:
    def __init__(
        self,
        seed: int = 42,
        vocab_size: int = 4096,
        word_length: int = 8,
        alphabet: str = "abcdefghijklmnopqrstuvwxyz",
    ):
        self.seed = int(seed)
        self.vocab_size = int(vocab_size)
        self.word_length = int(word_length)
        self.alphabet = alphabet
        self.vocab = build_vocab(self.seed, self.vocab_size, self.word_length, self.alphabet)

    def generate_words(self, n_words: int, seed_material: str, salt: str = "") -> str:
        if n_words <= 0:
            raise ValueError("n_words must be positive")
        rng = random.Random(_derive_seed(self.seed, seed_material, salt))
        words = [self.vocab[rng.randrange(self.vocab_size)] for _ in range(int(n_words))]
        return " ".join(words)

    def generate_prompt(
        self,
        target_tokens: int,
        seed_material: str,
        salt: str = "",
        tokenize_fn: Callable[[str], list[int] | None] | None = None,
        max_tokenize_attempts: int = 4,
        tolerance_ratio: float = 0.01,
    ) -> dict:
        """Generate a prompt targeting `target_tokens` server-side tokens.

        If tokenize_fn is provided (llama-server /tokenize), adjusts word count
        iteratively so the tokenizer token count matches the target within tolerance.
        Otherwise falls back to `target_tokens` words.
        """
        n_words = int(target_tokens)
        attempts = 0
        best: tuple[int, str, int | None] | None = None
        text = ""
        actual_tokens: int | None = None
        while attempts < max(1, int(max_tokenize_attempts)):
            attempts += 1
            text = self.generate_words(n_words, seed_material, salt)
            if tokenize_fn is None:
                actual_tokens = None
                break
            tokens = tokenize_fn(text)
            if tokens is None:
                actual_tokens = None
                break
            actual_tokens = len(tokens)
            if actual_tokens <= 0:
                break
            diff = abs(actual_tokens - target_tokens)
            tolerance = max(1, int(round(target_tokens * tolerance_ratio)))
            if diff <= tolerance:
                break
            if best is None or abs(actual_tokens - target_tokens) < abs(best[2] - target_tokens):
                best = (n_words, text, actual_tokens)
            ratio = target_tokens / float(actual_tokens)
            new_words = max(1, int(round(n_words * ratio)))
            if new_words == n_words:
                new_words = max(1, n_words + (1 if actual_tokens < target_tokens else -1))
            n_words = new_words
        # If the last attempt is worse than a previous best, use the best observed.
        if tokenize_fn is not None and actual_tokens is not None and best is not None:
            if abs(actual_tokens - target_tokens) > abs(best[2] - target_tokens):
                n_words, text, actual_tokens = best
        # For fallback without tokenize, approximate token count with word count.
        return {
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "word_count": len(text.split()),
            "target_tokens": int(target_tokens),
            "tokenizer_count": actual_tokens,
            "tokenize_attempts": attempts,
            "seed_material": seed_material,
            "salt": salt,
            "preview": text[:64],
        }


def word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = text.split()
    if n <= 0 or len(words) < n:
        return set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def pairwise_ngram_overlap(texts: Iterable[str], n: int = 5) -> list[dict]:
    """Return all pairwise word n-gram overlaps (counts and percentage)."""
    items = list(texts)
    grams = [word_ngrams(t, n) for t in items]
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            shared = grams[i] & grams[j]
            denom = max(1, min(len(grams[i]), len(grams[j])))
            pairs.append({
                "pair": [i, j],
                "shared_ngrams": len(shared),
                "overlap_ratio": len(shared) / denom,
                "overlap_pct": 100.0 * len(shared) / denom,
            })
    return pairs


def max_pairwise_overlap_pct(texts: Iterable[str], n: int = 5) -> float:
    pairs = pairwise_ngram_overlap(texts, n)
    if not pairs:
        return 0.0
    return max(p["overlap_pct"] for p in pairs)


def verify_prompt_uniqueness(prompt_metas: list[dict], n: int = 5) -> dict:
    """Check distinct SHA-256 hashes and zero word n-gram overlap across prompts."""
    hashes = [m["sha256"] for m in prompt_metas]
    texts = [m.get("text", "") for m in prompt_metas]
    unique_hashes = len(set(hashes)) == len(hashes)
    texts_available = all(texts)
    if texts_available:
        pairs = pairwise_ngram_overlap(texts, n)
        shared = sum(p["shared_ngrams"] for p in pairs)
        max_pct = max((p["overlap_pct"] for p in pairs), default=0.0)
    else:
        pairs = []
        shared = None
        max_pct = None
    verified = bool(
        len(hashes) == len(set(hashes))
        and (shared == 0 if shared is not None else unique_hashes)
    )
    return {
        "verified": verified,
        "hashes_unique": unique_hashes,
        "prompt_count": len(prompt_metas),
        "hashes": hashes,
        "ngram_n": n,
        "shared_ngrams": shared,
        "max_pairwise_overlap_pct": max_pct,
        "pairs": pairs,
    }
