"""Read-only comparison of two trained SVE checkpoints on identical examples.

Put alongside train_diversity.py and sve.py in the original repository.
Does not train or overwrite checkpoints. Defaults to the full validation/test splits unless subset limits are provided.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from sve import SVE
from train_diversity import get_loaders


def parse_args():
    p = argparse.ArgumentParser(description="Compare saved SVE ensembles")
    p.add_argument("--baseline", default="checkpoints/baseline/sve_cifar100_M4.pth")
    p.add_argument("--diversity", default="checkpoints/diversity/sve_cifar100_M4.pth")
    p.add_argument("--dataset", default="cifar100")
    p.add_argument("--backbone", default="vit_small_patch16_224.dino")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--n_members", type=int, default=4)
    p.add_argument("--init_std", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_samples", type=int, default=5000)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--out", "--output_dir", dest="output_dir", default="evaluation/diversity_comparison")
    return p.parse_args()


def predict_members(model, loader, device, name):
    model.eval()
    all_logits, all_labels = [], []
    with torch.inference_mode():
        for x, y in tqdm(loader, desc=f"{name} inference", leave=True):
            logits = model(x.to(device)).float()  # [B,M,C]
            if logits.ndim != 3:
                raise RuntimeError(f"Expected [B,M,C], got {tuple(logits.shape)}")
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def ece(probs, y, n_bins=15):
    confidences, guesses = probs.max(dim=-1)
    correct = guesses.eq(y).float()
    result = 0.0
    for j in range(n_bins):
        lo, hi = j / n_bins, (j + 1) / n_bins
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            result += float(mask.float().mean() * (confidences[mask].mean() - correct[mask].mean()).abs())
    return result


def auc_for_failure(scores, failure):
    """AUROC of uncertainty for detecting an incorrect ensemble prediction.

    Pairwise Mann-Whitney statistic, averaging ties. NaN if only one class.
    """
    scores = np.asarray(scores)
    failure = np.asarray(failure, dtype=bool)
    pos, neg = int(failure.sum()), int((~failure).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    return float((ranks[failure].sum() - pos * (pos + 1) / 2) / (pos * neg))


def summarize(logits, labels):
    # Both aggregation conventions are reported. The original train.py
    # evaluates softmax(mean logits), not mean(softmax(member logits)).
    probs = logits.softmax(dim=-1)                # [N,M,C]
    mean_probs = probs.mean(dim=1)                # [N,C]
    logits_avg_probs = logits.mean(dim=1).softmax(dim=-1)
    members_correct = logits.argmax(dim=-1).eq(labels[:, None])
    errors = (~members_correct).numpy().astype(float)
    n, m, _ = logits.shape

    entropy_of_mean = -(mean_probs * mean_probs.clamp_min(1e-12).log()).sum(dim=-1)
    mean_entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=1)
    mi = (entropy_of_mean - mean_entropy).clamp_min(0).numpy()

    def basic_metrics(ensemble_probs):
        pred = ensemble_probs.argmax(-1)
        correct = pred.eq(labels)
        true_prob = ensemble_probs.gather(1, labels[:, None]).squeeze(1)
        return {
            "accuracy": float(correct.float().mean()),
            "nll": float((-true_prob.clamp_min(1e-12).log()).mean()),
            "ece": ece(ensemble_probs, labels),
            "brier": float(((ensemble_probs - F.one_hot(labels, ensemble_probs.shape[-1]).float()) ** 2).sum(-1).mean()),
        }, correct.numpy()

    logits_metrics, logits_correct = basic_metrics(logits_avg_probs)
    prob_metrics, prob_correct = basic_metrics(mean_probs)

    pair_both_wrong, pair_corr, pair_joint_minus_indep = [], [], []
    for i in range(m):
        for j in range(i + 1, m):
            e_i, e_j = errors[:, i], errors[:, j]
            joint = float(np.mean(e_i * e_j))
            pair_both_wrong.append(joint)
            pair_joint_minus_indep.append(joint - float(e_i.mean() * e_j.mean()))
            if e_i.std() > 0 and e_j.std() > 0:
                pair_corr.append(float(np.corrcoef(e_i, e_j)[0, 1]))

    # MI is computed from member probabilities regardless of which prediction
    # aggregation rule defines an error. Evaluate both on the same MI ranking.
    sort_idx = np.argsort(mi, kind="mergesort")

    def uncertainty_metrics(correct):
        selective = {}
        for fraction in [1.0, 0.9, 0.8, 0.7]:
            k = max(1, int(np.floor(n * fraction)))
            selective[f"accuracy_at_{int(fraction * 100)}pct_coverage"] = float(
                np.mean(correct[sort_idx[:k]])
            )
        risks = np.cumsum(~correct[sort_idx]) / np.arange(1, n + 1)
        return {
            "mi_failure_auroc": auc_for_failure(mi, ~correct),
            "mi_aurc": float(risks.mean()),
            "selective_accuracy_by_mi": selective,
        }

    logit_uncertainty = uncertainty_metrics(logits_correct)
    prob_uncertainty = uncertainty_metrics(prob_correct)

    result = {
        "num_examples": n,
        "num_members": m,
        "mean_mi_nats": float(mi.mean()),
        "median_mi_nats": float(np.median(mi)),
        "mean_individual_accuracy": float(members_correct.float().mean()),
        "individual_accuracies": [float(z) for z in members_correct.float().mean(0)],
        "pairwise_both_wrong_rate": float(np.mean(pair_both_wrong)),
        "pairwise_error_correlation": float(np.mean(pair_corr)) if pair_corr else None,
        "pairwise_coerror_excess_over_independence": float(np.mean(pair_joint_minus_indep)),
        "logit_averaging": {**logits_metrics, **logit_uncertainty},
        "probability_averaging": {**prob_metrics, **prob_uncertainty},
        # Backwards-compatible keys: these historically used probability-averaged
        # correctness. Retained so existing downstream analysis doesn't break.
        "mi_failure_auroc": prob_uncertainty["mi_failure_auroc"],
        "mi_aurc": prob_uncertainty["mi_aurc"],
        "selective_probability_averaging": prob_uncertainty["selective_accuracy_by_mi"],
    }
    examples = {"label": labels.numpy(), "mi": mi, "correct_prob_avg": prob_correct.astype(int),
                "correct_logit_avg": logits_correct.astype(int), "member_errors": errors}
    return result, examples


def main():
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    args.device = device
    print(f"Device: {device}; split: {args.split}", flush=True)
    for ckpt in [args.baseline, args.diversity]:
        if not Path(ckpt).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    # Identical data and deterministic subset selection as training.
    _, val_loader, test_loader, num_classes = get_loaders(args)
    selected_loader = val_loader if args.split == "val" else test_loader
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    examples = {}
    reference_labels = None

    for name, ckpt in [("baseline", args.baseline), ("diversity", args.diversity)]:
        model = SVE(args.backbone, num_classes, args.n_members, args.init_std).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        logits, labels = predict_members(model, selected_loader, device, name)
        if reference_labels is not None and not torch.equal(labels, reference_labels):
            raise RuntimeError("The compared runs received different examples or ordering.")
        reference_labels = labels
        results[name], examples[name] = summarize(logits, labels)
        del model, logits
        if device == "mps":
            torch.mps.empty_cache()

    out_json = output / f"{args.split}_summary.json"
    out_json.write_text(json.dumps({"settings": vars(args), "metrics": results}, indent=2, allow_nan=False))
    out_csv = output / f"{args.split}_examples.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label", "baseline_mi", "diversity_mi",
                         "baseline_correct_prob_avg", "diversity_correct_prob_avg",
                         "baseline_correct_logit_avg", "diversity_correct_logit_avg"])
        for i in range(len(reference_labels)):
            writer.writerow([i, int(reference_labels[i]),
                float(examples["baseline"]["mi"][i]), float(examples["diversity"]["mi"][i]),
                int(examples["baseline"]["correct_prob_avg"][i]), int(examples["diversity"]["correct_prob_avg"][i]),
                int(examples["baseline"]["correct_logit_avg"][i]), int(examples["diversity"]["correct_logit_avg"][i])])

    fields = [
        ("Mean MI (nats)", "mean_mi_nats"),
        ("Mean member accuracy", "mean_individual_accuracy"),
        ("Both-wrong pair rate", "pairwise_both_wrong_rate"),
        ("Pairwise error correlation", "pairwise_error_correlation"),
        ("Co-error excess vs independence", "pairwise_coerror_excess_over_independence"),
    ]
    print("\n=== Matched checkpoint comparison (unscaled predictions) ===")
    print(f"{'Metric':38s} {'Baseline':>12s} {'Diversity':>12s} {'Difference':>12s}")
    for label, key in fields:
        a, b = results["baseline"][key], results["diversity"][key]
        if a is None or b is None:
            print(f"{label:38s} {str(a):>12s} {str(b):>12s} {'n/a':>12s}")
        else:
            print(f"{label:38s} {a:12.5f} {b:12.5f} {b-a:+12.5f}")
    for mode in ["logit_averaging", "probability_averaging"]:
        print(f"\n{mode} (MI-based uncertainty uses correctness from this aggregation):")
        for key in ["accuracy", "nll", "ece", "brier", "mi_failure_auroc", "mi_aurc"]:
            a, b = results["baseline"][mode][key], results["diversity"][mode][key]
            print(f"  {key:33s} {a:12.5f} {b:12.5f} {b-a:+12.5f}")
        print("  Selective accuracy by MI:")
        for key, a in results["baseline"][mode]["selective_accuracy_by_mi"].items():
            b = results["diversity"][mode]["selective_accuracy_by_mi"][key]
            print(f"    {key:31s} {a:12.5f} {b:12.5f} {b-a:+12.5f}")
    print(f"\nSaved {out_json} and {out_csv}")
    print("Note: error-correlation and MI quality use the SAME examples for both checkpoints.")


if __name__ == "__main__":
    main()
