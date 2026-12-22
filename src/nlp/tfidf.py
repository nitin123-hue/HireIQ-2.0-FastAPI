"""
Academic Implementation: Custom TF-IDF (Term Frequency - Inverse Document Frequency) from Scratch.

Strictly avoids external vectorizers (e.g. sklearn.feature_extraction.text.TfidfVectorizer).
Implements explicit mathematical formulas:

  1. Term Frequency (Normalized):
     TF(t, d) = count(t, d) / total_terms(d)
     
  2. Inverse Document Frequency (Smoothed):
     IDF(t) = ln((N + 1) / (DF(t) + 1)) + 1.0
     where N = total number of documents in corpus, DF(t) = document frequency of term t.
     
  3. TF-IDF Weighting:
     TFIDF(t, d) = TF(t, d) * IDF(t)
     
  4. Vector Representation:
     A dense vector v in R^|V| where v[i] = TFIDF(term_i, d).
"""

import math
from collections import Counter
from typing import List, Dict, Tuple, Optional
from ..preprocessing.tokenizer import tokenize
from .stemmer import stem_tokens

class CustomTFIDF:
    """
    NLP-First Custom TF-IDF engine designed from mathematical first principles.
    Provides identical vector space projection for both resumes and job descriptions.
    """
    def __init__(self, min_df: int = 1, remove_stopwords: bool = True, use_stemming: bool = False):
        self.min_df = min_df
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.idf_values: Dict[str, float] = {}
        self.df_counts: Dict[str, int] = {}
        self.num_docs: int = 0

    def tokenize_document(self, doc: str) -> List[str]:
        """
        Splits raw text into normalized tokens with optional stopword filtering and stemming.
        """
        tokens = tokenize(doc, remove_stopwords=self.remove_stopwords)
        if self.use_stemming:
            tokens = stem_tokens(tokens)
        return tokens

    def build_vocabulary(self, documents: List[str]) -> Dict[str, int]:
        """
        Extracts unique vocabulary across corpus and records Document Frequency (DF).
        Filters out low-frequency noise using min_df threshold.
        """
        self.num_docs = len(documents)
        df = Counter()
        
        tokenized_docs = [self.tokenize_document(doc) for doc in documents]
        for tokens in tokenized_docs:
            unique_tokens = set(tokens)
            for tok in unique_tokens:
                df[tok] += 1
                
        # Filter terms by min_df threshold
        vocab_terms = sorted([term for term, count in df.items() if count >= self.min_df])
        self.vocab = {term: idx for idx, term in enumerate(vocab_terms)}
        self.inverse_vocab = {idx: term for term, idx in self.vocab.items()}
        self.df_counts = {term: df[term] for term in self.vocab}
        
        return self.vocab

    def calculate_tf(self, document: str) -> Dict[str, float]:
        """
        Calculates normalized Term Frequency:
          TF(t, d) = count(t, d) / total_terms(d)
        """
        tokens = self.tokenize_document(document)
        total_terms = len(tokens)
        if total_terms == 0:
            return {}
        
        counts = Counter(tokens)
        tf = {term: count / total_terms for term, count in counts.items()}
        return tf

    def calculate_idf(self, documents: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Calculates smoothed Inverse Document Frequency:
          IDF(t) = ln((N + 1) / (DF(t) + 1)) + 1.0
        Smoothing ensures non-zero denominators and well-behaved logarithmic scaling.
        """
        if not self.vocab and documents:
            self.build_vocabulary(documents)
            
        N = max(self.num_docs, 1)
        self.idf_values = {}
        for term in self.vocab:
            df = self.df_counts.get(term, 0)
            # Mathematical formulation: ln((N + 1) / (DF(t) + 1)) + 1.0
            val = math.log((N + 1) / (1 + df)) + 1.0
            self.idf_values[term] = val
            
        return self.idf_values

    def transform(self, document: str) -> List[float]:
        """
        Projects a single document into the learned TF-IDF vector space:
          vector[i] = TF(term_i, doc) * IDF(term_i)
        """
        tf = self.calculate_tf(document)
        vector = [0.0] * len(self.vocab)
        
        for term, tf_val in tf.items():
            if term in self.vocab:
                idx = self.vocab[term]
                idf_val = self.idf_values.get(term, 1.0)
                vector[idx] = tf_val * idf_val
                
        return vector

    def fit_transform(self, documents: List[str]) -> List[List[float]]:
        """
        Fits vocabulary and IDF statistics on corpus, then transforms all documents.
        """
        self.build_vocabulary(documents)
        self.calculate_idf(documents)
        return [self.transform(doc) for doc in documents]

    def get_top_terms(self, vector: List[float], top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Returns top-K terms by TF-IDF weight for interpretability, ranking, and UI inspection.
        """
        indexed_scores = [(self.inverse_vocab[i], score) for i, score in enumerate(vector) if score > 0]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_k]
