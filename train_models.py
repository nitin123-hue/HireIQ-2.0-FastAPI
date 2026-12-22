import os
import glob
import pandas as pd
from src.parser import parse_document
from src.nlp.word2vec import CustomWord2Vec


def train_all_models():
    """
    Academic Training Script: Custom Skip-Gram Negative Sampling Word2Vec from Scratch.
    Trains on the full 450-resume corpus + benchmark JDs with fixed seed=42.
    """
    print("==================================================")
    print("HireIQ: Training Custom SGNS Word2Vec (From Scratch)")
    print("==================================================")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    resumes_csv = os.path.join(base_dir, "data", "resumes", "resumes.csv")
    cv_dir = os.path.join(base_dir, "data", "resumes")
    jd_dir = os.path.join(base_dir, "data", "job_descriptions")
    w2v_dir = os.path.join(base_dir, "models", "word2vec")
    os.makedirs(w2v_dir, exist_ok=True)

    corpus_texts = []
    if os.path.exists(resumes_csv):
        df = pd.read_csv(resumes_csv)
        kaggle_texts = df["resume_text"].dropna().tolist()
        corpus_texts.extend(kaggle_texts)
        print(f"Loaded {len(kaggle_texts)} real candidate resumes from {resumes_csv}.")

    for fpath in glob.glob(os.path.join(cv_dir, "*.*")):
        if not fpath.endswith(".csv"):
            txt = parse_document(fpath)
            if txt and not txt.startswith("Error"):
                corpus_texts.append(txt)

    for fpath in glob.glob(os.path.join(jd_dir, "*.txt")):
        txt = parse_document(fpath)
        if txt and not txt.startswith("Error"):
            corpus_texts.append(txt)

    print(f"Total training corpus size: {len(corpus_texts)} domain documents.")

    w2v = CustomWord2Vec(
        embedding_dim=64,
        window_size=4,
        min_count=2,
        seed=42,
        subsample_t=1e-3,
        neg_samples=5,
        loss_type="negative_sampling",
    )
    print("Training Skip-Gram Negative Sampling Word2Vec (dim=64, window=4, min_count=2, epochs=15, lr=0.01, seed=42)...")
    w2v.train(corpus_texts, epochs=15, lr=0.01, batch_size=4096, verbose=True)

    w2v_path = os.path.join(w2v_dir, "word2vec_model.json")
    w2v.save(w2v_path)
    print(f"\n[OK] Word2Vec training complete!")
    print(f"  Vocabulary size:     {w2v.vocab_size} unique words")
    print(f"  Embedding dimension: {w2v.embedding_dim}")
    print(f"  Training pairs:      {w2v.hyperparameters.get('num_pairs')}")
    print(f"  Loss progression:    {w2v.training_loss_history}")
    print(f"  Model saved to:      {w2v_path}")

    test_terms = ["python", "java", "sql", "aws", "linux", "developer", "learning"]
    print("\nLearned Semantic Neighbors (Cosine Similarity):")
    for t in test_terms:
        sims = w2v.most_similar(t, top_k=5)
        sim_str = ", ".join([f"{w} ({s:.3f})" for w, s in sims])
        print(f"  > '{t}': {sim_str}")


if __name__ == "__main__":
    train_all_models()
