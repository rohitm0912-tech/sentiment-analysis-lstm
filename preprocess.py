"""Text cleaning, vocabulary building, and sequence encoding utilities."""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def clean_text(text: str) -> str:
    """Lowercase text, remove punctuation, and normalize whitespace."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Tokenize cleaned text into whitespace-separated word tokens."""
    return clean_text(text).split()


@dataclass
class Vocabulary:
    """Simple word vocabulary used by the LSTM model."""

    token_to_idx: dict
    idx_to_token: list
    pad_idx: int = 0
    unk_idx: int = 1

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        max_vocab_size: int = 20_000,
        min_freq: int = 2,
    ) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        idx_to_token = [PAD_TOKEN, UNK_TOKEN]
        for token, count in counter.most_common(max_vocab_size - len(idx_to_token)):
            if count < min_freq:
                break
            idx_to_token.append(token)

        token_to_idx = {token: idx for idx, token in enumerate(idx_to_token)}
        return cls(token_to_idx=token_to_idx, idx_to_token=idx_to_token)

    def encode(self, text: str, max_length: int = 256) -> List[int]:
        """Convert text into a padded/truncated list of token ids."""
        ids = [self.token_to_idx.get(token, self.unk_idx) for token in tokenize(text)]
        ids = ids[:max_length]
        if len(ids) < max_length:
            ids.extend([self.pad_idx] * (max_length - len(ids)))
        return ids

    def to_dict(self) -> dict:
        return {
            "token_to_idx": self.token_to_idx,
            "idx_to_token": self.idx_to_token,
            "pad_idx": self.pad_idx,
            "unk_idx": self.unk_idx,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocabulary":
        return cls(
            token_to_idx=payload["token_to_idx"],
            idx_to_token=payload["idx_to_token"],
            pad_idx=payload.get("pad_idx", 0),
            unk_idx=payload.get("unk_idx", 1),
        )


def texts_to_sequences(
    texts: Sequence[str],
    vocab: Vocabulary,
    max_length: int = 256,
) -> List[List[int]]:
    """Encode many text samples into fixed-length integer sequences."""
    return [vocab.encode(text, max_length=max_length) for text in texts]
