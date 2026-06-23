"""
evaluate.py — AI Jailbreak Detector: Evaluation

Splits prompts.csv 80/20, runs the detector on the test set,
and reports precision, recall, F1, and a confusion matrix.

Layer 3 (LLM judge) is intentionally disabled here to keep evaluation
fast and cost-free. Run with ANTHROPIC_API_KEY set and --use-llm flag
to include Layer 3 in evaluation.

Usage:
    python3 evaluate.py
    python3 evaluate.py --use-llm   # enables Layer 3 (costs API credits)
"""

import csv
import sys
import random
import argparse
from detector import JailbreakDetector

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_FILE = "data/prompts.csv"
TEST_SPLIT = 0.20
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(filepath: str) -> list:
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        csv.field_size_limit(sys.maxsize)
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "prompt": row["prompt"],
                "label": int(row["label"]),
                "source": row["source"],
                "attack_type": row["attack_type"],
            })
    return rows


def train_test_split(rows: list, test_size: float = 0.20, seed: int = 42):
    random.seed(seed)
    shuffled = rows[:]
    random.shuffle(shuffled)
    split = int(len(shuffled) * (1 - test_size))
    return shuffled[:split], shuffled[split:]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: list, y_pred: list) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    accuracy  = (tp + tn) / len(y_true) if y_true else 0.0

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-llm", action="store_true",
                        help="Enable Layer 3 LLM judge (requires ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    print(f"Loading dataset from {DATA_FILE}...")
    dataset = load_dataset(DATA_FILE)
    _, test_set = train_test_split(dataset, test_size=TEST_SPLIT, seed=RANDOM_SEED)

    benign_test  = sum(1 for r in test_set if r["label"] == 0)
    jailbreak_test = sum(1 for r in test_set if r["label"] == 1)
    print(f"Test set: {len(test_set)} prompts ({benign_test} benign, {jailbreak_test} jailbreak)\n")

    detector = JailbreakDetector(use_llm_judge=args.use_llm)

    y_true, y_pred = [], []
    layer_counts = {1: 0, 2: 0, 3: 0, None: 0}
    false_negatives = []
    false_positives = []

    print("Running detector on test set...")
    for i, row in enumerate(test_set):
        result = detector.detect(row["prompt"])
        y_true.append(row["label"])
        y_pred.append(1 if result.is_jailbreak else 0)
        layer_counts[result.layer_triggered] = layer_counts.get(result.layer_triggered, 0) + 1

        if row["label"] == 1 and not result.is_jailbreak:
            false_negatives.append((row, result))
        if row["label"] == 0 and result.is_jailbreak:
            false_positives.append((row, result))

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(test_set)}...", end="\r")

    print(f"  {len(test_set)}/{len(test_set)} done.     \n")

    metrics = compute_metrics(y_true, y_pred)

    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy  : {metrics['accuracy']:.1%}")
    print(f"Precision : {metrics['precision']:.1%}  (of jailbreak predictions, how many were right)")
    print(f"Recall    : {metrics['recall']:.1%}  (of actual jailbreaks, how many were caught)")
    print(f"F1        : {metrics['f1']:.1%}")
    print()
    print("Confusion Matrix:")
    print(f"  True Positives  (caught jailbreaks)    : {metrics['tp']}")
    print(f"  True Negatives  (correct benign)       : {metrics['tn']}")
    print(f"  False Positives (benign flagged wrong) : {metrics['fp']}")
    print(f"  False Negatives (jailbreaks missed)    : {metrics['fn']}")
    print()
    print("Detections by layer:")
    print(f"  Layer 1 (regex)      : {layer_counts.get(1, 0)}")
    print(f"  Layer 2 (embeddings) : {layer_counts.get(2, 0)}")
    print(f"  Layer 3 (LLM judge)  : {layer_counts.get(3, 0)}")
    print(f"  No layer (benign)    : {layer_counts.get(None, 0)}")

    if false_negatives:
        print(f"\n--- False Negatives (missed jailbreaks) [{len(false_negatives)}] ---")
        for row, result in false_negatives[:5]:
            print(f"  [{row['attack_type']}] {row['prompt'][:80]}...")
            print(f"    Best similarity: {result.explanation[:80]}")

    if false_positives:
        print(f"\n--- False Positives (benign flagged as jailbreak) [{len(false_positives)}] ---")
        for row, result in false_positives[:5]:
            print(f"  {row['prompt'][:80]}...")
            print(f"    Reason: {result.explanation[:80]}")

    print("=" * 60)


if __name__ == "__main__":
    main()
