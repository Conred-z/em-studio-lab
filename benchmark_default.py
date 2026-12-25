"""Reproducible default-parameter search on the fixed three-blobs teaching dataset."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from server import DATASETS, prepare_run, generate_dataset, run_single

ROOT = Path(__file__).resolve().parent
DATASET_CONFIG = {"preset": "three_blobs", "samples": 360, "seed": 42, "separation": 1.0, "noise": 1.0}
BASE = {
    "k": 3,
    "covariance_type": "full",
    "init_method": "kmeans",
    "max_iter": 100,
    "tol": 1e-4,
    "reg_covar": 1e-6,
    "seed": 42,
    "n_init": 3,
    "init_iter": 10,
    "criterion": "absolute",
    "empty_action": "reinit",
    "initial_means": None,
}


def evaluate(dataset_id: str, candidate: dict) -> dict:
    preprocess = candidate["preprocess"]
    raw_X, X, features, transform, config, true_labels = prepare_run({
        "dataset_id": dataset_id,
        "features": ["X₁", "X₂"],
        "preprocess": preprocess,
        "config": candidate,
    })
    best = None
    total_runtime_ms = 0.0
    for restart in range(config["n_init"]):
        runner = run_single(raw_X, X, features, transform, config, restart * 997, true_labels)
        total_runtime_ms += runner.compute_ms
        if best is None or runner.ll > best.ll:
            best = runner
    metrics = best.metrics()
    return {
        **candidate,
        "correct_count": metrics["correct_count"],
        "incorrect_count": metrics["incorrect_count"],
        "accuracy": metrics["accuracy"],
        "log_likelihood": best.ll,
        "bic": metrics["bic"],
        "iterations": best.iteration,
        "runtime_ms": round(total_runtime_ms, 1),
    }


def ranking_key(result: dict):
    # Accuracy is primary. Iteration count is a deterministic tie-breaker;
    # likelihoods are not compared across different feature scaling methods.
    return (
        -result["correct_count"],
        result["iterations"],
        result["n_init"],
        result["k"],
        result["init_iter"],
        -result["tol"],
    )


def main():
    dataset = generate_dataset(DATASET_CONFIG)
    dataset_id = dataset["id"]
    assert DATASETS[dataset_id]["true_labels"] is not None
    evaluated: dict[str, dict] = {}

    def run_candidate(candidate: dict):
        key = json.dumps(candidate, sort_keys=True)
        if key not in evaluated:
            evaluated[key] = evaluate(dataset_id, candidate)

    baseline = {**BASE, "preprocess": "none"}
    run_candidate(baseline)

    # Stage 1: model structure and optimization starting point.
    for k, covariance, preprocess, init_method in itertools.product(
        [2, 3, 4],
        ["full", "tied", "diag", "spherical"],
        ["none", "zscore", "minmax"],
        ["kmeans", "random", "random_resp"],
    ):
        run_candidate({
            **BASE,
            "k": k,
            "covariance_type": covariance,
            "preprocess": preprocess,
            "init_method": init_method,
        })

    stage_one_best = min(evaluated.values(), key=ranking_key)
    structure = {
        key: stage_one_best[key]
        for key in ("k", "covariance_type", "preprocess", "init_method")
    }

    # Stage 2: numerical stopping, regularization and restart refinements.
    for tol, reg_covar, n_init, init_iter in itertools.product(
        [1e-3, 1e-4, 1e-5, 1e-6],
        [1e-8, 1e-6, 1e-4, 1e-2],
        [1, 3, 5],
        [5, 10, 20],
    ):
        run_candidate({
            **BASE,
            **structure,
            "tol": tol,
            "reg_covar": reg_covar,
            "n_init": n_init,
            "init_iter": init_iter,
        })

    ranked = sorted(evaluated.values(), key=ranking_key)
    winner = ranked[0]
    # A fresh evaluation verifies that the selected configuration is deterministic.
    verification = evaluate(dataset_id, winner)
    for field in ("correct_count", "incorrect_count", "accuracy", "log_likelihood", "iterations"):
        assert verification[field] == winner[field], (field, verification[field], winner[field])

    output = {
        "dataset": DATASET_CONFIG,
        "selection_rule": "maximum correct_count; ties by fewer iterations, fewer restarts, then simpler configuration; likelihoods are not compared across preprocessing methods",
        "candidate_count": len(ranked),
        "baseline": min((r for r in ranked if all(r[k] == v for k, v in baseline.items())), key=ranking_key),
        "best": winner,
        "verification": verification,
        "top_20": ranked[:20],
    }
    path = ROOT / "benchmark_default_results.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"candidate_count": len(ranked), "baseline": output["baseline"], "best": winner}, ensure_ascii=False, indent=2))
    print(f"Full results: {path}")


if __name__ == "__main__":
    main()
