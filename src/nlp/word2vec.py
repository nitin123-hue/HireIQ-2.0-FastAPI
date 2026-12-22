"""
Academic Implementation: Custom Skip-Gram Word2Vec Model from Scratch.

Supports:
  - Frequent-word subsampling (Mikolov et al., 2013)
  - Negative-sampling loss (SGNS, default) and full-softmax option (for teaching)
  - No pair cap: trains across the full document corpus with shuffled batches
  - TF-IDF-weighted document pooling + top principal component removal (SIF-style)
  - Lazy PyTorch import so inference/loading works without torch installed
"""

import json
import math
import random
from collections import Counter
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

from ..preprocessing.tokenizer import tokenize
from .similarity import cosine_similarity


class CustomWord2Vec:
    """
    From-scratch Skip-Gram Word2Vec training and SIF-pooled inference engine.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        window_size: int = 4,
        min_count: int = 2,
        seed: int = 42,
        subsample_t: float = 1e-3,
        neg_samples: int = 5,
        loss_type: str = "negative_sampling",
    ):
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.min_count = min_count
        self.seed = seed
        self.subsample_t = subsample_t
        self.neg_samples = neg_samples
        self.loss_type = loss_type

        self.word2id: Dict[str, int] = {}
        self.id2word: Dict[int, str] = {}
        self.word_counts: Dict[str, int] = {}
        self.idf_weights: Dict[str, float] = {}
        self.principal_component: Optional[List[float]] = None
        self.vocab_size: int = 0
        self.vectors: Dict[str, List[float]] = {}
        self.training_loss_history: List[float] = []
        self.hyperparameters: Dict[str, Any] = {
            "embedding_dim": embedding_dim,
            "window_size": window_size,
            "min_count": min_count,
            "seed": seed,
            "subsample_t": subsample_t,
            "neg_samples": neg_samples,
            "loss_type": loss_type,
        }

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    def build_vocab(self, corpus_tokens: List[List[str]]):
        """
        Builds vocabulary filtered by min_count, plus corpus IDF weights for pooling.
        Reserves index 0 for <UNK>.
        """
        counts = Counter()
        df_counts = Counter()
        for doc_tokens in corpus_tokens:
            counts.update(doc_tokens)
            df_counts.update(set(doc_tokens))

        filtered = sorted([word for word, count in counts.items() if count >= self.min_count])

        self.word2id = {"<UNK>": 0}
        self.id2word = {0: "<UNK>"}
        self.word_counts = {"<UNK>": 1}
        n_docs = max(len(corpus_tokens), 1)
        self.idf_weights = {"<UNK>": 1.0}

        for idx, word in enumerate(filtered, start=1):
            self.word2id[word] = idx
            self.id2word[idx] = word
            self.word_counts[word] = int(counts[word])
            self.idf_weights[word] = float(math.log((n_docs + 1) / (1 + df_counts[word])) + 1.0)

        self.vocab_size = len(self.word2id)

    def _subsample_tokens(self, token_ids: List[int], total_tokens: int, id_counts: List[int]) -> List[int]:
        """Mikolov frequent-word subsampling: P_keep(w) = min(1, (sqrt(f/t) + 1) * t / f)."""
        if total_tokens <= 0 or self.subsample_t <= 0:
            return token_ids
        kept = []
        for tid in token_ids:
            freq = id_counts[tid] / total_tokens
            if freq <= 0:
                continue
            p_keep = min(1.0, (math.sqrt(freq / self.subsample_t) + 1.0) * (self.subsample_t / freq))
            if random.random() <= p_keep:
                kept.append(tid)
        return kept

    def generate_training_pairs(self, corpus_tokens: List[List[str]]) -> List[Tuple[int, int]]:
        """
        Generates ALL (target, context) pairs across the full corpus with frequent-word
        subsampling and dynamic window radius. No artificial 150k cap.
        """
        id_counts = [self.word_counts.get(self.id2word[i], 1) for i in range(self.vocab_size)]
        total_tokens = sum(id_counts[1:])

        pairs: List[Tuple[int, int]] = []
        for tokens in corpus_tokens:
            raw_ids = [self.word2id.get(w, 0) for w in tokens]
            raw_ids = [tid for tid in raw_ids if tid != 0]
            token_ids = self._subsample_tokens(raw_ids, total_tokens, id_counts)
            length = len(token_ids)
            for i, target_id in enumerate(token_ids):
                # Dynamic window improves syntactic vs semantic balance
                w_rad = random.randint(1, self.window_size)
                start = max(0, i - w_rad)
                end = min(length, i + w_rad + 1)
                for j in range(start, end):
                    if i != j:
                        pairs.append((target_id, token_ids[j]))
        return pairs

    def fit_sif(self, corpus_texts: List[str]):
        """
        Computes and stores the top principal component (SIF-style, Arora et al. 2017)
        across TF-IDF-weighted document embeddings of the corpus.
        """
        if not corpus_texts or not self.vectors:
            self.principal_component = None
            return

        doc_vecs = []
        # Compute raw TF-IDF weighted vectors (without PC removal yet)
        saved_pc = self.principal_component
        self.principal_component = None
        for text in corpus_texts:
            vec = self.get_document_vector(text)
            if any(v != 0.0 for v in vec):
                doc_vecs.append(vec)
        self.principal_component = saved_pc

        if len(doc_vecs) < 2:
            self.principal_component = None
            return

        mat = np.asarray(doc_vecs, dtype=np.float64)
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        self.principal_component = vt[0].tolist()

    def train(
        self,
        corpus_texts: List[str],
        epochs: int = 15,
        lr: float = 0.005,
        batch_size: int = 1024,
        verbose: bool = True,
    ):
        """
        Executes reproducible Skip-Gram training (lazy-importing PyTorch).
        Supports negative sampling (default) and full softmax (teaching mode).
        """
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torch.optim as optim

        self._set_seed(self.seed)
        corpus_tokens = [tokenize(text, remove_stopwords=True) for text in corpus_texts]
        self.build_vocab(corpus_tokens)

        if self.vocab_size <= 1:
            return

        pairs = self.generate_training_pairs(corpus_tokens)
        if not pairs:
            return

        self.hyperparameters = {
            "embedding_dim": self.embedding_dim,
            "window_size": self.window_size,
            "min_count": self.min_count,
            "seed": self.seed,
            "subsample_t": self.subsample_t,
            "neg_samples": self.neg_samples,
            "loss_type": self.loss_type,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "num_pairs": len(pairs),
        }

        targets_tensor = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        contexts_tensor = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        num_pairs = len(pairs)

        self.training_loss_history = []

        if self.loss_type == "softmax":
            class _SkipGramSoftmax(nn.Module):
                def __init__(self, v_size: int, dim: int):
                    super().__init__()
                    self.embeddings = nn.Embedding(v_size, dim)
                    self.linear = nn.Linear(dim, v_size, bias=False)

                def forward(self, target_ids):
                    return self.linear(self.embeddings(target_ids))

            model = _SkipGramSoftmax(self.vocab_size, self.embedding_dim)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)
            model.train()
            for epoch in range(epochs):
                perm = torch.randperm(num_pairs)
                t_shuf = targets_tensor[perm]
                c_shuf = contexts_tensor[perm]
                total_loss = 0.0
                num_batches = 0
                for start in range(0, num_pairs, batch_size):
                    end = min(start + batch_size, num_pairs)
                    optimizer.zero_grad()
                    loss = criterion(model(t_shuf[start:end]), c_shuf[start:end])
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    num_batches += 1
                avg_loss = round(total_loss / max(num_batches, 1), 4)
                self.training_loss_history.append(avg_loss)
                if verbose:
                    print(f"  [Word2Vec Softmax] Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}", flush=True)

            model.eval()
            with torch.no_grad():
                weights = model.embeddings.weight.data.cpu().numpy()
        else:
            class _SkipGramNS(nn.Module):
                def __init__(self, v_size: int, dim: int):
                    super().__init__()
                    self.in_embeddings = nn.Embedding(v_size, dim)
                    self.out_embeddings = nn.Embedding(v_size, dim)
                    init_range = 0.5 / dim
                    self.in_embeddings.weight.data.uniform_(-init_range, init_range)
                    self.out_embeddings.weight.data.zero_()

                def forward(self, target_ids, pos_ids, neg_ids):
                    v_in = self.in_embeddings(target_ids)     # [B, D]
                    v_pos = self.out_embeddings(pos_ids)      # [B, D]
                    v_neg = self.out_embeddings(neg_ids)      # [B, K, D]
                    pos_score = torch.sum(v_in * v_pos, dim=-1)
                    neg_score = torch.bmm(v_neg, v_in.unsqueeze(2)).squeeze(2)
                    pos_loss = -F.logsigmoid(pos_score)
                    neg_loss = -F.logsigmoid(-neg_score).sum(dim=-1)
                    return (pos_loss + neg_loss).mean()

            # Build O(1) unigram noise lookup table weighted by count^0.75
            counts_arr = np.array(
                [self.word_counts.get(self.id2word[i], 1) for i in range(self.vocab_size)],
                dtype=np.float64,
            )
            counts_arr[0] = 0.0
            noise_weights = np.power(counts_arr, 0.75)
            noise_probs = noise_weights / noise_weights.sum()
            table_size = 500_000
            table_counts = np.maximum(1, np.round(noise_probs * table_size)).astype(np.int64)
            table_counts[0] = 0
            unigram_table = torch.from_numpy(np.repeat(np.arange(self.vocab_size, dtype=np.int64), table_counts))
            actual_table_len = len(unigram_table)

            model = _SkipGramNS(self.vocab_size, self.embedding_dim)
            optimizer = optim.Adam(model.parameters(), lr=lr)
            model.train()
            for epoch in range(epochs):
                perm = torch.randperm(num_pairs)
                t_shuf = targets_tensor[perm]
                c_shuf = contexts_tensor[perm]
                total_loss = 0.0
                num_batches = 0
                for start in range(0, num_pairs, batch_size):
                    end = min(start + batch_size, num_pairs)
                    bsz = end - start
                    neg_idx = torch.randint(0, actual_table_len, (bsz, self.neg_samples))
                    neg_ids = unigram_table[neg_idx]
                    optimizer.zero_grad()
                    loss = model(t_shuf[start:end], c_shuf[start:end], neg_ids)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    num_batches += 1
                avg_loss = round(total_loss / max(num_batches, 1), 4)
                self.training_loss_history.append(avg_loss)
                if verbose:
                    print(f"  [Word2Vec SGNS] Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}", flush=True)

            model.eval()
            with torch.no_grad():
                weights = model.in_embeddings.weight.data.cpu().numpy()

        self.vectors = {}
        for word, idx in self.word2id.items():
            self.vectors[word] = weights[idx].tolist()

        self.fit_sif(corpus_texts)

    def get_word_vector(self, word: str) -> List[float]:
        word = word.lower().strip()
        if word in self.vectors:
            return self.vectors[word]
        return self.vectors.get("<UNK>", [0.0] * self.embedding_dim)

    def get_document_vector(self, text: str, tfidf_model=None) -> List[float]:
        """
        Computes TF-IDF-weighted document representation with SIF top principal
        component removal (Arora et al., 2017).
        """
        tokens = tokenize(text, remove_stopwords=True)
        if not tokens or not self.vectors:
            return [0.0] * self.embedding_dim

        in_vocab_tokens = [w for w in tokens if w in self.vectors and w != "<UNK>"]
        if not in_vocab_tokens:
            return [0.0] * self.embedding_dim

        tf_counts = Counter(in_vocab_tokens)
        total_in_vocab = len(in_vocab_tokens)

        doc_vec = np.zeros(self.embedding_dim, dtype=np.float64)
        total_weight = 0.0
        for word, cnt in tf_counts.items():
            tf = cnt / total_in_vocab
            if tfidf_model is not None and word in getattr(tfidf_model, "idf_values", {}):
                idf = tfidf_model.idf_values[word]
            else:
                idf = self.idf_weights.get(word, 1.0)
            w = tf * idf
            doc_vec += w * np.asarray(self.vectors[word], dtype=np.float64)
            total_weight += w

        if total_weight > 0:
            doc_vec /= total_weight

        if self.principal_component is not None and len(self.principal_component) == self.embedding_dim:
            u = np.asarray(self.principal_component, dtype=np.float64)
            norm_u = np.linalg.norm(u)
            if norm_u > 0:
                u = u / norm_u
                doc_vec = doc_vec - np.dot(doc_vec, u) * u

        return doc_vec.tolist()

    def most_similar(self, word: str, top_k: int = 5) -> List[Tuple[str, float]]:
        word = word.lower().strip()
        if word not in self.vectors:
            return []

        target_vec = self.vectors[word]
        sims = []
        for other_w, other_vec in self.vectors.items():
            if other_w == word or other_w == "<UNK>":
                continue
            sim = cosine_similarity(target_vec, other_vec)
            sims.append((other_w, round(sim, 4)))

        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:top_k]

    def save(self, filepath: str):
        data = {
            "embedding_dim": self.embedding_dim,
            "window_size": self.window_size,
            "min_count": self.min_count,
            "seed": self.seed,
            "subsample_t": self.subsample_t,
            "neg_samples": self.neg_samples,
            "loss_type": self.loss_type,
            "vocab_size": self.vocab_size,
            "training_loss_history": self.training_loss_history,
            "hyperparameters": self.hyperparameters,
            "word2id": self.word2id,
            "id2word": {int(k): v for k, v in self.id2word.items()},
            "word_counts": self.word_counts,
            "idf_weights": self.idf_weights,
            "principal_component": self.principal_component,
            "vectors": self.vectors,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(
            embedding_dim=data.get("embedding_dim", 64),
            window_size=data.get("window_size", 4),
            min_count=data.get("min_count", 2),
            seed=data.get("seed", 42),
            subsample_t=data.get("subsample_t", 1e-3),
            neg_samples=data.get("neg_samples", 5),
            loss_type=data.get("loss_type", "negative_sampling"),
        )
        obj.word2id = data.get("word2id", {})
        obj.id2word = {int(k): v for k, v in data.get("id2word", {}).items()}
        obj.vocab_size = data.get("vocab_size") or len(obj.word2id)
        obj.word_counts = data.get("word_counts", {})
        obj.idf_weights = data.get("idf_weights", {})
        obj.principal_component = data.get("principal_component")
        obj.vectors = data.get("vectors", {})
        obj.training_loss_history = data.get("training_loss_history", [])
        obj.hyperparameters = data.get("hyperparameters", obj.hyperparameters)
        return obj
