import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRIC_FILES = {
    "Zero-shot": Path("outputs/exaone_zeroshot_metrics.json"),
    "Few-shot": Path("outputs/exaone_fewshot_metrics.json"),
    "QLoRA": Path("outputs/exaone_lora_metrics.json"),
}


def load_metrics():
    metrics = {}
    for name, path in METRIC_FILES.items():
        with path.open("r", encoding="utf-8") as f:
            metrics[name] = json.load(f)
    return metrics


def save_result_bar_chart(metrics, out_path):
    labels = list(metrics.keys())
    keys = [
        ("emotion_span_exact_match", "Emotion Exact"),
        ("cause_span_exact_match", "Cause Exact"),
        ("pair_exact_match", "Pair Exact"),
    ]

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, title) in enumerate(keys):
        values = [metrics[label][key] for label in labels]
        ax.bar(x + (i - 1) * width, values, width, label=title)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("EXAONE ECPE Exact Match Results")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_exact_vs_char_f1(metrics, out_path):
    qlora = metrics["QLoRA"]
    labels = ["Emotion", "Cause"]
    exact = [
        qlora["emotion_span_exact_match"],
        qlora["cause_span_exact_match"],
    ]
    char_f1 = [
        qlora["emotion_span_char_f1"],
        qlora["cause_span_char_f1"],
    ]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, exact, width, label="Exact Match")
    ax.bar(x + width / 2, char_f1, width, label="Char-F1")

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("QLoRA Exact Match vs Character F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics()
    save_result_bar_chart(metrics, out_dir / "result_bar_chart.png")
    save_exact_vs_char_f1(metrics, out_dir / "exact_vs_char_f1.png")

    print("[DONE] figures/result_bar_chart.png")
    print("[DONE] figures/exact_vs_char_f1.png")


if __name__ == "__main__":
    main()
