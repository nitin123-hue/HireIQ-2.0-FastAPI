"""
Academic Implementation: Pure Python N-Gram Generator from Scratch.

Generates contiguous sequences of n items from tokenized text.
Strictly avoids external NLP libraries (e.g. nltk.util.ngrams).

Fundamental for multi-word technical terminology detection in recruitment:
  - Unigrams (n=1): 'python', 'docker', 'react'
  - Bigrams  (n=2): 'machine learning', 'deep learning', 'cloud computing'
  - Trigrams (n=3): 'natural language processing', 'machine learning engineer'
"""

from typing import List

def generate_ngrams(tokens: List[str], n: int) -> List[str]:
    """
    Generates n-grams of degree n from an ordered sequence of tokens.
    
    Formula:
      Given T = [t_0, t_1, ..., t_{m-1}],
      n-grams(T, n) = [" ".join(T[i : i + n]) for i in 0 ... m - n]
      
    Args:
        tokens: List of individual token strings.
        n: The degree of the n-gram (1 for unigram, 2 for bigram, etc.).
        
    Returns:
        List of concatenated n-gram strings.
    """
    if not tokens or n < 1:
        return []
    if len(tokens) < n:
        return []
    
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

def generate_unigrams(tokens: List[str]) -> List[str]:
    """Generates unigrams (single tokens) from token list."""
    return [tok for tok in tokens if tok]

def generate_bigrams(tokens: List[str]) -> List[str]:
    """Generates bigrams (two contiguous words) from token list."""
    return generate_ngrams(tokens, n=2)

def generate_trigrams(tokens: List[str]) -> List[str]:
    """Generates trigrams (three contiguous words) from token list."""
    return generate_ngrams(tokens, n=3)

def extract_all_ngrams(tokens: List[str], min_n: int = 1, max_n: int = 3) -> List[str]:
    """
    Extracts all n-grams across a range [min_n, max_n] inclusive.
    Preserves ordering from unigrams through trigrams.
    """
    combined: List[str] = []
    for n in range(min_n, max_n + 1):
        combined.extend(generate_ngrams(tokens, n=n))
    return combined
