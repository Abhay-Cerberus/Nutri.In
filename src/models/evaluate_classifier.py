"""Stage 3 evaluation, domain-gap comparison, confusion matrix, and latency benchmarking."""

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.models.dataset import ManifestImageDataset, build_khana_transforms
from src.models.train_classifier import compute_topk_correct, create_classifier_model


def compute_classification_report_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    low_acc_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Compute confusion matrix, per-class accuracy, macro accuracy, and classes <70%."""
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class = []
    flagged_low = []
    for idx, name in enumerate(class_names):
        support = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        acc = (correct / support) if support > 0 else 0.0
        entry = {"label_idx": idx, "class_name": name, "support": support, "correct": correct, "accuracy": round(acc, 4)}
        per_class.append(entry)
        if support > 0 and acc < low_acc_threshold:
            flagged_low.append(entry)

    evaluated_accs = [e["accuracy"] for e in per_class if e["support"] > 0]
    overall_acc = float(np.trace(cm) / max(1, cm.sum()))
    return {
        "overall_top1": round(overall_acc, 4),
        "macro_accuracy": round(float(np.mean(evaluated_accs)) if evaluated_accs else 0.0, 4),
        "per_class": per_class,
        "flagged_below_70pct": flagged_low,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_figure(cm: List[List[int]], class_names: Sequence[str], out_path: str, title: str) -> None:
    """Render normalized confusion matrix heatmap for paper figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(cm, dtype=np.float32)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def benchmark_latency(model, image_size: int, device_str: str, runs: int = 50, warmup: int = 10) -> Dict[str, float]:
    """Measure single-image inference latency (mean, p50, p95 ms)."""
    import torch

    device = torch.device(device_str)
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times_ms: List[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "device": device_str,
        "mean_ms": round(float(np.mean(times_ms)), 2),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
    }


def evaluate_manifest(model, manifest_csv: str, root_dir: str, image_size: int, device, batch_size: int = 64, path_col: str = "rel_path", label_col: str = "label_idx", class_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Evaluate a loaded PyTorch model on a CSV split manifest."""
    import torch
    from torch.utils.data import DataLoader

    tf = build_khana_transforms(image_size, is_train=False)
    ds = ManifestImageDataset(manifest_csv, root_dir, transform=tf, path_col=path_col, label_col=label_col)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    y_true: List[int] = []
    y_pred: List[int] = []
    top3_hits = 0
    top5_hits = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            hits = compute_topk_correct(logits, targets, topk=(1, 3, 5))
            top3_hits += hits[3]
            top5_hits += hits[5]
            total += targets.size(0)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    names = list(class_names or [str(i) for i in range(max(y_true + [0]) + 1)])
    report = compute_classification_report_metrics(y_true, y_pred, names)
    report["top3"] = round(top3_hits / max(1, total), 4)
    report["top5"] = round(top5_hits / max(1, total), 4)
    report["samples"] = total
    return report


def evaluate_web_estimated_domain_shift(
    model,
    web_dir: str,
    class_names: Sequence[str],
    image_size: int,
    device,
) -> Optional[Dict[str, Any]]:
    """Evaluate trained classifier on exact-scope-matched Tarla Dalal web_estimated photos."""
    import csv
    import torch

    from src.models.dataset import load_rgb_image
    from src.utils.audit_web_estimated import EXACT_TITLE_ALIASES

    csv_path = os.path.join(web_dir, "annotations.csv")
    if not os.path.isfile(csv_path):
        return None

    dish_to_idx = {name: i for i, name in enumerate(class_names)}
    tf = build_khana_transforms(image_size, is_train=False)
    y_true: List[int] = []
    y_pred: List[int] = []
    top3_hits = 0
    low_conf_count = 0

    model.eval()
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    with torch.no_grad():
        for row in rows:
            dish_id = EXACT_TITLE_ALIASES.get(row.get("recipe_title", "").strip().lower())
            if not dish_id or dish_id not in dish_to_idx:
                continue
            img_path = os.path.join(web_dir, row.get("filename", ""))
            if not os.path.isfile(img_path):
                continue
            tensor = tf(load_rgb_image(img_path)).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            conf, pred_idx = probs.max(dim=1)
            top3_idx = logits.topk(min(3, len(class_names)), dim=1).indices.squeeze(0).tolist()
            true_idx = dish_to_idx[dish_id]
            y_true.append(true_idx)
            y_pred.append(int(pred_idx.item()))
            if true_idx in top3_idx:
                top3_hits += 1
            if float(conf.item()) < 0.70:
                low_conf_count += 1

    if not y_true:
        return None
    report = compute_classification_report_metrics(y_true, y_pred, class_names)
    report["top3"] = round(top3_hits / len(y_true), 4)
    report["samples"] = len(y_true)
    report["low_conf_below_70_count"] = low_conf_count
    return report


def format_stage3_markdown(output: Dict[str, Any]) -> str:
    """Format Stage 3 classification, latency, and domain-shift results as Markdown."""
    kh = output["khana_test"]
    lines = [
        f"# Stage 3 Classification Evaluation (`{output['model_name']}`)\n",
        f"- **Checkpoint:** `{output.get('checkpoint', '')}`",
        f"- **Khana-30 Test (`n={kh['samples']}`):** Top-1 = **{kh['overall_top1']*100:.2f}%** | "
        f"Top-3 = **{kh.get('top3', 0)*100:.2f}%** | Top-5 = **{kh['top5']*100:.2f}%** | "
        f"Macro Acc = **{kh['macro_accuracy']*100:.2f}%**",
        f"- **CPU Latency (batch=1):** mean `{output['latency_cpu']['mean_ms']} ms` "
        f"(p50 `{output['latency_cpu']['p50_ms']} ms`, p95 `{output['latency_cpu']['p95_ms']} ms`)",
    ]
    if "latency_gpu" in output:
        g = output["latency_gpu"]
        lines.append(
            f"- **GPU Latency (batch=1):** mean `{g['mean_ms']} ms` (p50 `{g['p50_ms']} ms`, p95 `{g['p95_ms']} ms`)"
        )
    if "web_estimated_domain_test" in output:
        wd = output["web_estimated_domain_test"]
        lines.append(
            f"- **Cross-Source Web Domain Test (`web_estimated`, `n={wd['samples']}`):** "
            f"Top-1 = **{wd['overall_top1']*100:.2f}%** (drop `{output['web_domain_gap_top1_drop']*100:+.2f} pp`) | "
            f"Top-3 = **{wd['top3']*100:.2f}%** | Flagged `<70%` conf: `{wd['low_conf_below_70_count']}/{wd['samples']}`"
        )
    if kh["flagged_below_70pct"]:
        weak = ", ".join(f"`{c['class_name']}` ({c['accuracy']*100:.1f}%)" for c in kh["flagged_below_70pct"])
        lines.append(f"- **Classes below 70% accuracy:** {weak}")
    else:
        lines.append("- **Classes below 70% accuracy:** None (`30/30` classes >= 70%)")
    return "\n".join(lines) + "\n"


def main() -> int:
    import torch

    parser = argparse.ArgumentParser(description="Evaluate Stage 3 classifier and domain shift.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--khana-test-csv", default=os.path.join("data", "splits", "khana_30_test.csv"))
    parser.add_argument("--khana-root", default=os.path.join("data", "raw", "khana", "dataset", "khana"))
    parser.add_argument("--weighed-val-csv", default=None, help="Optional Stage 2 val split CSV for domain-gap eval.")
    parser.add_argument("--weighed-root", default=os.path.join("data", "raw", "weighed_photos"))
    parser.add_argument("--web-dir", default=os.path.join("data", "raw", "weighed_photos", "web_estimated"))
    parser.add_argument("--out-json", default=os.path.join("data", "processed", "stage3_eval.json"))
    parser.add_argument("--out-md", default=os.path.join("data", "processed", "stage3_eval_summary.md"))
    parser.add_argument("--cm-fig", default=os.path.join("docs", "figures", "stage3_confusion_matrix.png"))
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_classifier_model(ckpt["model_name"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    class_names = [c["dish_id"] for c in ckpt["classes"]]
    image_size = int(ckpt.get("image_size", 224))

    khana_report = evaluate_manifest(model, args.khana_test_csv, args.khana_root, image_size, device, class_names=class_names)
    save_confusion_matrix_figure(khana_report["confusion_matrix"], class_names, args.cm_fig, title=f"{ckpt['model_name']} Khana Test Confusion Matrix")

    output: Dict[str, Any] = {
        "model_name": ckpt["model_name"],
        "checkpoint": args.checkpoint.replace("\\", "/"),
        "khana_test": khana_report,
        "latency_cpu": benchmark_latency(model, image_size, "cpu"),
    }
    if torch.cuda.is_available():
        output["latency_gpu"] = benchmark_latency(model, image_size, "cuda")
    model.to(device)

    if args.weighed_val_csv and os.path.isfile(args.weighed_val_csv):
        weighed_report = evaluate_manifest(
            model, args.weighed_val_csv, args.weighed_root, image_size, device,
            path_col="filename", label_col="label_idx", class_names=class_names,
        )
        output["weighed_val"] = weighed_report
        output["domain_gap_top1_drop"] = round(khana_report["overall_top1"] - weighed_report["overall_top1"], 4)

    web_report = evaluate_web_estimated_domain_shift(model, args.web_dir, class_names, image_size, device)
    if web_report is not None:
        output["web_estimated_domain_test"] = web_report
        output["web_domain_gap_top1_drop"] = round(khana_report["overall_top1"] - web_report["overall_top1"], 4)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    md_text = format_stage3_markdown(output)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

