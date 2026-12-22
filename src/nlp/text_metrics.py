"""
From-Scratch Text Generation / Summary Evaluation Metrics: BLEU & ROUGE.
Strictly pure Python (no nltk, sacrebleu, or rouge-score).
"""

import math
from collections import Counter
from typing import Dict, List
from ..preprocessing.tokenizer import tokenize


def _ngram_counts(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(reference: str, hypothesis: str, max_n: int = 2) -> float:
    """
    Computes smoothed BLEU-N score (default BLEU-2) between reference and hypothesis strings.
    """
    ref_tokens = tokenize(reference, remove_stopwords=False)
    hyp_tokens = tokenize(hypothesis, remove_stopwords=False)
    if not ref_tokens or not hyp_tokens:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        ref_ng = _ngram_counts(ref_tokens, n)
        hyp_ng = _ngram_counts(hyp_tokens, n)
        total_hyp = sum(hyp_ng.values())
        if total_hyp == 0:
            precisions.append(0.0)
            continue
        clipped = sum(min(cnt, ref_ng[ng]) for ng, cnt in hyp_ng.items())
        # Add-1 smoothing on n > 1 to avoid zeroing short summary sentences
        if n == 1:
            precisions.append(clipped / total_hyp)
        else:
            precisions.append((clipped + 1.0) / (total_hyp + 1.0))

    if any(p <= 0 for p in precisions):
        return 0.0

    log_avg = sum(math.log(p) for p in precisions) / max_n
    r_len, h_len = len(ref_tokens), len(hyp_tokens)
    bp = 1.0 if h_len > r_len else math.exp(1.0 - (r_len / max(h_len, 1)))
    return round(bp * math.exp(log_avg), 4)


def compute_rouge_1(reference: str, hypothesis: str) -> Dict[str, float]:
    """Computes unigram ROUGE-1 Precision, Recall, and F1."""
    ref_tokens = tokenize(reference, remove_stopwords=False)
    hyp_tokens = tokenize(hypothesis, remove_stopwords=False)
    if not ref_tokens or not hyp_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    ref_c = Counter(ref_tokens)
    hyp_c = Counter(hyp_tokens)
    overlap = sum(min(cnt, ref_c[w]) for w, cnt in hyp_c.items())

    prec = overlap / len(hyp_tokens)
    rec = overlap / len(ref_tokens)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def compute_rouge_l(reference: str, hypothesis: str) -> Dict[str, float]:
    """Computes Longest Common Subsequence (LCS) ROUGE-L Precision, Recall, and F1."""
    ref_tokens = tokenize(reference, remove_stopwords=False)
    hyp_tokens = tokenize(hypothesis, remove_stopwords=False)
    m, n = len(ref_tokens), len(hyp_tokens)
    if m == 0 or n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ri = ref_tokens[i - 1]
        row_curr = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, n + 1):
            if ri == hyp_tokens[j - 1]:
                row_curr[j] = row_prev[j - 1] + 1
            else:
                row_curr[j] = row_curr[j - 1] if row_curr[j - 1] >= row_prev[j] else row_prev[j]

    lcs = dp[m][n]
    prec = lcs / n
    rec = lcs / m
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
