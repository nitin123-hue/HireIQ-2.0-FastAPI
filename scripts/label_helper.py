"""
Interactive CLI Helper for Labelling Resume-JD Pairs in data/labels/pairs.csv.

Usage:
    python scripts/label_helper.py
    python scripts/label_helper.py --limit 20
"""

import argparse
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

LABELS_PATH = os.path.join("data", "labels", "pairs.csv")
RESUMES_PATH = os.path.join("data", "resumes", "resumes.csv")
JD_DIR = os.path.join("data", "job_descriptions")


def run_labeller(limit: int = 25):
    if not os.path.exists(LABELS_PATH):
        print(f"File not found: {LABELS_PATH}")
        return

    pairs_df = pd.read_csv(LABELS_PATH, dtype={"candidate_id": str})
    resumes_df = pd.read_csv(RESUMES_PATH, dtype={"ID": str})
    resume_map = dict(zip(resumes_df["ID"], resumes_df["resume_text"]))

    jd_texts = {}
    for fname in os.listdir(JD_DIR):
        if fname.endswith(".txt"):
            jd_key = fname.replace(".txt", "")
            with open(os.path.join(JD_DIR, fname), "r", encoding="utf-8") as f:
                jd_texts[jd_key] = f.read()

    pending = pairs_df[pairs_df["label"].isna() | (pairs_df["label"].astype(str).str.strip() == "")]
    print(f"Total pairs: {len(pairs_df)} | Already labelled: {len(pairs_df) - len(pending)} | Pending: {len(pending)}")
    if pending.empty:
        print("All pairs are already labelled!")
        return

    labelled_now = 0
    for idx in pending.index:
        if labelled_now >= limit:
            break
        row = pairs_df.loc[idx]
        cid = str(row["candidate_id"])
        jd_id = str(row["jd_id"])
        cat = str(row.get("category", ""))

        print("\n" + "=" * 75)
        print(f"Pair {row['pair_id']} | Candidate: {cid} ({cat}) | JD: {jd_id}")
        print("-" * 75)
        print("JD SUMMARY:")
        print(jd_texts.get(jd_id, "")[:400])
        print("-" * 75)
        print("RESUME SNIPPET:")
        print(str(resume_map.get(cid, ""))[:900])
        print("=" * 75)

        choice = input("Label [1=Relevant, 0.5=Partial, 0=Not Relevant, s=Skip, q=Quit]: ").strip().lower()
        if choice == "q":
            break
        if choice == "s" or choice not in {"1", "0.5", "0"}:
            continue

        note = input("Optional note (Enter to skip): ").strip()
        pairs_df.at[idx, "label"] = float(choice)
        pairs_df.at[idx, "binary_relevant"] = 1 if float(choice) >= 0.5 else 0
        if note:
            pairs_df.at[idx, "notes"] = note
        pairs_df.at[idx, "status"] = "labelled"
        labelled_now += 1
        pairs_df.to_csv(LABELS_PATH, index=False)
        print(f"Saved! ({labelled_now} labelled this session)")

    print("Session complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive HireIQ Pair Labelling Helper")
    parser.add_argument("--limit", type=int, default=25, help="Max pairs to label in this session")
    args = parser.parse_args()
    run_labeller(limit=args.limit)
