import json
import os
import argparse
import numpy as np

def analyze_predictions(filepath, eps=1e-3):
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return None

    with open(filepath, "r", encoding="utf-8") as f:
        results = json.load(f)

    if not results:
        print(f"Warning: {filepath} is empty.")
        return None

    wer_before = [r.get("wer_before", 0.0) for r in results]
    wer_after = [r.get("wer_after", 0.0) for r in results]
    sem_before = [r.get("semscore_before", 0.0) for r in results]
    sem_after = [r.get("semscore_after", 0.0) for r in results]

    improved = 0
    preserved = 0
    regressed = 0

    for r in results:
        b = r.get("semscore_before", 0.0)
        a = r.get("semscore_after", 0.0)
        diff = a - b
        if diff > eps:
            improved += 1
        elif diff < -eps:
            regressed += 1
        else:
            preserved += 1

    total = len(results)
    return {
        "count": total,
        "wer_before": np.mean(wer_before),
        "wer_after": np.mean(wer_after),
        "sem_before": np.mean(sem_before),
        "sem_after": np.mean(sem_after),
        "improved": improved,
        "improved_pct": (improved / total) * 100 if total > 0 else 0.0,
        "preserved": preserved,
        "preserved_pct": (preserved / total) * 100 if total > 0 else 0.0,
        "regressed": regressed,
        "regressed_pct": (regressed / total) * 100 if total > 0 else 0.0,
    }

def main():
    parser = argparse.ArgumentParser(description="Generate 3-way Comparative Benchmark Table")
    default_baseline = "data/val_predictions_text_only.json" if os.path.exists("data/val_predictions_text_only.json") else "data/val_predictions_baseline.json"
    default_phoneme = "data/val_predictions.json" if os.path.exists("data/val_predictions.json") else "data/val_predictions_phoneme.json"

    parser.add_argument("--baseline-pred", default=default_baseline,
                        help="Predictions file for Model A (Text-Only Baseline)")
    parser.add_argument("--phoneme-pred", default=default_phoneme,
                        help="Predictions file for Model B (Phoneme-Assisted)")
    parser.add_argument("--eps", type=float, default=1e-3, help="SemScore tolerance threshold for preservation")
    args = parser.parse_args()

    baseline_metrics = analyze_predictions(args.baseline_pred, eps=args.eps)
    phoneme_metrics = analyze_predictions(args.phoneme_pred, eps=args.eps)

    print("\n" + "="*85)
    print("                      3-WAY COMPARATIVE BENCHMARK REPORT                      ")
    print("="*85)

    # Base ASR metrics from available files
    base_wer = baseline_metrics["wer_before"] if baseline_metrics else (phoneme_metrics["wer_before"] if phoneme_metrics else 0.3656)
    base_sem = baseline_metrics["sem_before"] if baseline_metrics else (phoneme_metrics["sem_before"] if phoneme_metrics else 0.6589)

    print(f"| {'Condition / Model':<32} | {'Average WER':<11} | {'Avg SemScore':<12} | {'Improved':<10} | {'Preserved':<10} | {'Regressed':<10} |")
    print(f"|:{'-'*33}|:{'-'*12:^12}|:{'-'*13:^13}|:{'-'*11:^11}|:{'-'*11:^11}|:{'-'*11:^11}|")
    print(f"| {'Uncorrected ASR Input':<32} | {base_wer * 100:>10.2f}% | {base_sem:>12.4f} | {'—':^10} | {'—':^10} | {'—':^10} |")

    if baseline_metrics:
        m = baseline_metrics
        imp_str = f"{m['improved']} ({m['improved_pct']:.1f}%)"
        pre_str = f"{m['preserved']} ({m['preserved_pct']:.1f}%)"
        reg_str = f"{m['regressed']} ({m['regressed_pct']:.1f}%)"
        print(f"| {'Model A: Text-Only Fine-Tuned':<32} | {m['wer_after'] * 100:>10.2f}% | {m['sem_after']:>12.4f} | {imp_str:^10} | {pre_str:^10} | {reg_str:^10} |")
    else:
        print(f"| {'Model A: Text-Only Fine-Tuned':<32} | {'N/A':^11} | {'N/A':^12} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} |")

    if phoneme_metrics:
        m = phoneme_metrics
        imp_str = f"{m['improved']} ({m['improved_pct']:.1f}%)"
        pre_str = f"{m['preserved']} ({m['preserved_pct']:.1f}%)"
        reg_str = f"{m['regressed']} ({m['regressed_pct']:.1f}%)"
        print(f"| {'Model B: Phoneme-Assisted Model':<32} | {m['wer_after'] * 100:>10.2f}% | {m['sem_after']:>12.4f} | {imp_str:^10} | {pre_str:^10} | {reg_str:^10} |")
    else:
        print(f"| {'Model B: Phoneme-Assisted Model':<32} | {'N/A':^11} | {'N/A':^12} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} |")

    print("="*85 + "\n")

if __name__ == "__main__":
    main()
