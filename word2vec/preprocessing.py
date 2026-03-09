import re
import numpy as np
from collections import Counter

"""
Text preprocessing utilities for the NumPy Word2Vec implementation.

This module contains functions for:
- tokenizing raw text
- filtering infrequent words
- building vocabulary mappings
- generating skip-gram training pairs
"""

def tokenize(text: str) -> list[str]:
    """
    Tokenize raw text into lowercase word tokens.

    Extracts alphabetic word sequences and converts them to lowercase.
    Args:
        text: Raw input text.
    Returns:
        List of tokens extracted from the text.
    """
    pattern = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
    return pattern.findall(text.lower())

def filter_tokens(tokens, min_count=5):
    """
    Filter tokens based on their frequency.

    Remove tokens that appear less than min_count times.
    Args:
        tokens: List of tokens to filter.
        min_count: Minimum number of occurrences for a token to be kept.
    Returns:
        Filtered list of tokens.
    """
    counts = Counter(tokens)
    return [tok for tok in tokens if counts[tok] >= min_count]

def build_vocab(tokens: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """
    Build vocabulary mappings between words and integer IDs.

    Word2Vec operates on integer indices rather than strings. This function assigns a unique
    integer ID to each word in the vocabulary.
    Args:
        tokens: Tokenized corpus.
    Returns:
        Mapping dictionaries for word to ID and ID to word.
    """
    vocab = sorted(set(tokens))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    id_to_word = {i: word for i, word in enumerate(vocab)}
    return word_to_id, id_to_word

def generate_train_data(tokens: list[str], word_to_id: dict[str, int], window: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate training pairs for the Skip-Gram model.

    For each token in the corpus, the center word is paired with all surrounding words within a specified window.

    Example (window=2):
        center = "quick"
        context = ["the", "brown", "fox", "jumped]
    Args:
        tokens: Tokenized corpus.
        word_to_id: Mapping from words to IDs.
        window: Size of the context window.

    Returns:
        Arrays of center word IDs and context word IDs.
    """
    centers = []
    context = []

    for i in range(len(tokens)):
        # Determine context window boundaries
        left = max(0, i - window)
        right = min(len(tokens), i + window + 1)

        for j in range(left, right):
            if j != i:
                # Foreach context word, add center word and context word to training data
                centers.append(word_to_id[tokens[i]])
                context.append(word_to_id[tokens[j]])

    return np.asarray(centers, dtype=np.int64), np.asarray(context, dtype=np.int64)