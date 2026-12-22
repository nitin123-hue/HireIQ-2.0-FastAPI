import math
from typing import List, Iterable

def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    """
    Computes cosine similarity between two numerical vectors from mathematical fundamentals.
    Formula: cosine(A, B) = (A · B) / (||A|| * ||B||)
    """
    a_list = list(a)
    b_list = list(b)
    
    if len(a_list) != len(b_list) or len(a_list) == 0:
        return 0.0
        
    dot = sum(x * y for x, y in zip(a_list, b_list))
    norm_a = math.sqrt(sum(x * x for x in a_list))
    norm_b = math.sqrt(sum(y * y for y in b_list))
    
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
        
    return dot / (norm_a * norm_b)

def jaccard_similarity(set_a, set_b) -> float:
    """
    Computes Jaccard similarity between two sets/iterables: |A ∩ B| / |A ∪ B|
    """
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    s_a = set(set_a)
    s_b = set(set_b)
    intersection = len(s_a.intersection(s_b))
    union = len(s_a.union(s_b))
    return intersection / union if union > 0 else 0.0

def euclidean_distance(a: Iterable[float], b: Iterable[float]) -> float:
    """
    Computes Euclidean distance sqrt(sum((x - y)^2))
    """
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
