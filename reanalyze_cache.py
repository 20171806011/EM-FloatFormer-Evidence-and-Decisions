"""Held-out ablation of the second window's within-sector code in the s17 cache.

Run from any directory. --upstream checks the published source against the
bundled extract. --write regenerates derived files, otherwise they are checked.
Python 3.9+ standard library.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "stage3c_counts.json"
RESULTS = ROOT / "results" / "cache_ablation.json"
TASKS = ("q1", "q3")
COMMIT = "bbc76e3813a24840b9821c59cb8047cb85652575"
UPSTREAM_PATH = "research/stage3c/D/results.json"
BLOB = "13d79eaf0cb1c06e12de242286d854714a2e3781"
SHA256 = "ad43cb45d7a0815f0e05976a13aee6a3ff97750899f47fc8a55f39ad0e93a83a"


def extract(source):
    raw = source.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    header = f"blob {len(raw)}\0".encode("ascii")
    blob = hashlib.sha1(header + raw).hexdigest()
    if (blob, sha256) != (BLOB, SHA256):
        raise ValueError("Upstream bytes differ from the pinned Git blob")
    original = json.loads(raw)
    train, test, choices = {}, {}, {}
    for task in TASKS:
        rows = original["tasks"][task]["cells"]
        if [row["cell"] for row in rows] != list(range(16)):
            raise ValueError("Unexpected representative row order")
        train[task] = [row["counts"] for row in rows]
        test[task] = original["confirmation"]["counts"][task]
        choices[task] = [row["chosen"] for row in rows]
    return {
        "source": {
            "url": f"https://github.com/20171806011/EM-FloatFormer/blob/{COMMIT}/{UPSTREAM_PATH}",
            "git_blob_sha1": blob,
            "sha256": sha256,
        },
        "layout": {
            "window_code": "z = 4*r + j; r is the quarter-turn sector, j the within-sector code",
            "row": "4*j1 + j2; one pair of cache codes per independent mother",
            "columns_q1": "((X2-X1) - (r2-r1)) mod 4, ordered 0,1,2,3",
            "columns_q3": "(sector of noisy retransmitted third window - r1) mod 4, ordered 0,1,2,3",
            "population": "s17; 2 dB; known omega +0.35 rad/step; sigma 0.10 rad/sqrt(step); h=ell=2; no pilot",
            "fit_paths": "tasks.<task>.cells[i].counts",
            "test_paths": "confirmation.counts.<task>[i]",
            "released_top1_paths": "tasks.<task>.cells[i].chosen",
        },
        "fit": {"mothers": original["mothers"], "seed": original["PCG64_seed"], "counts": train},
        "test": {"mothers": original["confirmation_mothers"], "seed": original["confirmation_seed"], "counts": test},
        "released_top1": choices,
    }


def probabilities(counts):
    # Jeffreys smoothing for a four-category multinomial, after pooling.
    return [(n + 0.5) / (sum(counts) + 2) for n in counts]


def winner(prob):
    best = max(prob)
    if prob.count(best) != 1:
        raise ValueError("Observed a tie in the fitted row")
    return prob.index(best)


def paired_se(total, sum_x, sum_x2):
    # Standard error of the mean from N independent mothers, conditional on fit.
    return math.sqrt(max(0.0, (sum_x2 / total - (sum_x / total) ** 2) / (total - 1)))


def analyze_task(study, task):
    train = study["fit"]["counts"][task]
    test = study["test"]["counts"][task]
    n = study["test"]["mothers"]
    for sample, rows in (("fit", train), ("test", test)):
        if len(rows) != 16 or any(len(row) != 4 or any(type(x) is not int or x < 0 for x in row) for row in rows):
            raise ValueError(f"Invalid count matrix for {sample} {task}")
        if sum(map(sum, rows)) != study[sample]["mothers"]:
            raise ValueError(f"Wrong mother count for {sample} {task}")

    pooled = []
    for first_code in range(4):
        fine_rows = train[4 * first_code:4 * first_code + 4]
        pooled.append(probabilities([sum(column) for column in zip(*fine_rows)]))

    coarse_hits = fine_hits = different = corrected = newly_wrong = 0
    full_nll_sum = coarse_nll_sum = delta_sum = delta_sq_sum = 0.0
    full_choices = []
    for cell, (fit_counts, future_counts) in enumerate(zip(train, test)):
        fine = probabilities(fit_counts)
        coarse = pooled[cell // 4]
        fine_top, coarse_top = winner(fine), winner(coarse)
        full_choices.append(fine_top)
        fine_hits += future_counts[fine_top]
        coarse_hits += future_counts[coarse_top]
        if fine_top != coarse_top:
            different += sum(future_counts)
            corrected += future_counts[fine_top]
            newly_wrong += future_counts[coarse_top]
        for pf, pc, count in zip(fine, coarse, future_counts):
            delta = math.log(pf / pc)  # coarse NLL minus fine NLL
            full_nll_sum -= count * math.log(pf)
            coarse_nll_sum -= count * math.log(pc)
            delta_sum += count * delta
            delta_sq_sum += count * delta * delta

    if fine_hits - coarse_hits != corrected - newly_wrong:
        raise ValueError("Inconsistent paired accuracy counts")
    return {
        "fit_full_top1_by_j1_j2": [full_choices[start:start + 4] for start in range(0, 16, 4)],
        "fit_coarse_top1_by_j1": [winner(row) for row in pooled],
        "fit_full_matches_released_all_cells": full_choices == study["released_top1"][task],
        "test_mothers": n,
        "mothers_with_different_top1": different,
        "coarse_correct": coarse_hits,
        "full_correct": fine_hits,
        "corrected_by_full": corrected,
        "new_errors_by_full": newly_wrong,
        "accuracy_coarse": coarse_hits / n,
        "accuracy_full": fine_hits / n,
        "accuracy_gain_full_minus_coarse": (fine_hits - coarse_hits) / n,
        "accuracy_gain_paired_se": paired_se(n, corrected - newly_wrong, corrected + newly_wrong),
        "nll_coarse_nats": coarse_nll_sum / n,
        "nll_full_nats": full_nll_sum / n,
        "nll_gain_coarse_minus_full_nats": delta_sum / n,
        "nll_gain_paired_se_nats": paired_se(n, delta_sum, delta_sq_sum),
    }


def check_or_write(path, obj, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
    else:
        saved = json.loads(path.read_text(encoding="utf-8"))
        compare(saved, obj, str(path))


def compare(saved, actual, key):
    # math.log can differ in the last bit across platforms.
    if type(saved) is not type(actual):
        raise ValueError(f"Type mismatch: {key}")
    if isinstance(saved, dict):
        if saved.keys() != actual.keys():
            raise ValueError(f"Different fields: {key}")
        for field in saved:
            compare(saved[field], actual[field], f"{key}.{field}")
    elif isinstance(saved, list):
        if len(saved) != len(actual):
            raise ValueError(f"Different list lengths: {key}")
        for i, (a, b) in enumerate(zip(saved, actual)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(saved, float):
        if not math.isclose(saved, actual, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f"Numerical mismatch: {key}")
    elif saved != actual:
        raise ValueError(f"Value mismatch: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="byte-exact upstream D/results.json")
    parser.add_argument("--write", action="store_true", help="write derived results and, with --upstream, the extract")
    args = parser.parse_args()
    if args.upstream:
        study = extract(args.upstream)
        check_or_write(DATA, study, args.write)
    else:
        study = json.loads(DATA.read_text(encoding="utf-8"))
    result = {
        "fit_mothers": study["fit"]["mothers"],
        "fit_seed": study["fit"]["seed"],
        "test_mothers": study["test"]["mothers"],
        "test_seed": study["test"]["seed"],
        "pseudocount_per_output_class_per_fitted_row": 0.5,
        "input_ablation": "Remove j2; keep r1, r2 and j1. Full and coarse rules use the same first-stage mothers.",
        "evaluation": "One canonical label per mother per task. Paired standard errors condition on the two fitted rules.",
        "tasks": {task: analyze_task(study, task) for task in TASKS},
    }
    check_or_write(RESULTS, result, args.write)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
