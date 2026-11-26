"""Enumerate source uncertainty for a symmetric four-state receiver; standard library only."""

import argparse
import json
import math
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


STATES = range(4)
SOURCES = ("copy", "unrelated", "fresh")
A, C, D = Q(7, 10), Q(17, 20), Q(1, 4)
B, E = (1 - A) / 3, (1 - C) / 3
OUT = Path(__file__).resolve().parent / "results" / "exact.json"


def channel(reading, truth, correct):
    return correct if reading == truth else (1 - correct) / 3


def normalize(masses):
    total = sum(masses)
    if not total:
        raise ValueError("Posterior requested for an impossible observation")
    return [p / total for p in masses]


class Risk:
    def __init__(self):
        self.accuracy = Q(0)
        self.log_loss = 0.0
        self.brier = Q(0)

    def add(self, truth_masses, forecast, first_read):
        # Retain the original label if it is still optimal on an exact tie.
        decision = max(STATES, key=lambda t: (forecast[t], t == first_read))
        self.accuracy += truth_masses[decision]
        for t, mass in enumerate(truth_masses):
            if mass:
                self.log_loss -= float(mass) * math.log(forecast[t])
                self.brier += mass * sum((int(k == t) - p) ** 2 for k, p in enumerate(forecast))

    def as_dict(self):
        return {"top1_accuracy": float(self.accuracy), "log_loss_nats": self.log_loss,
                "brier_sum_over_four_classes": float(self.brier)}


def evaluate(fresh):
    unrelated = 1 - D - fresh
    if min(fresh, unrelated) < 0:
        raise ValueError("Source probabilities must be nonnegative")
    initial, mixed, informed, assumed_fresh = (Risk() for _ in range(4))
    total_mass, posterior_shift = Q(0), Q(0)
    conditional_mi, misspecification_kl = 0.0, 0.0

    for y, z in product(STATES, repeat=2):
        # Uniform prior times first-read likelihood. Each list indexes the true state.
        y_mass = [channel(y, t, A) / 4 for t in STATES]
        fresh_kernel = [channel(z, t, C) for t in STATES]
        branches = {
            "copy": [p * D * int(z == y) for p in y_mass],
            "unrelated": [p * unrelated / 4 for p in y_mass],
            "fresh": [p * fresh * k for p, k in zip(y_mass, fresh_kernel)],
        }
        masses = [sum(branches[s][t] for s in SOURCES) for t in STATES]
        total_mass += sum(masses)
        if not sum(masses):
            continue
        prior, posterior = normalize(y_mass), normalize(masses)
        fresh_forecast = normalize([p * k for p, k in zip(y_mass, fresh_kernel)])
        initial.add(masses, prior, y)
        mixed.add(masses, posterior, y)
        assumed_fresh.add(masses, fresh_forecast, y)
        for submasses in branches.values():
            if sum(submasses):
                informed.add(submasses, normalize(submasses), y)
        for t, mass in enumerate(masses):
            if mass:
                conditional_mi += float(mass) * math.log(posterior[t] / prior[t])
                misspecification_kl += float(mass) * math.log(posterior[t] / fresh_forecast[t])
        posterior_shift += sum(masses) * sum((p - q) ** 2 for p, q in zip(posterior, prior))

    delta = B * (fresh * C + unrelated / 4) - A * (fresh * E + unrelated / 4)
    expected_top1 = A + 3 * max(Q(0), delta)
    # Independent closed forms from conflict-cell symmetry and source revelation.
    checks = [
        total_mass == 1,
        initial.accuracy == A,
        mixed.accuracy == expected_top1,
        informed.accuracy == A + fresh * (C - A),
        assumed_fresh.accuracy == D * A + unrelated / 4 + fresh * C,
        initial.brier - mixed.brier == posterior_shift,
        math.isclose(initial.log_loss - mixed.log_loss, conditional_mi, abs_tol=1e-12),
        math.isclose(assumed_fresh.log_loss - mixed.log_loss, misspecification_kl, abs_tol=1e-12),
        (conditional_mi > 1e-12) == (fresh > 0),
    ]
    if not all(checks):
        raise AssertionError(f"Verification failed at fresh probability {fresh}: {checks}")

    return {
        "source_probabilities": {"copy": float(D), "unrelated": float(unrelated), "fresh": float(fresh)},
        "conflict_margin_before_uniform_prior": float(delta),
        "first_only": initial.as_dict(), "hidden_source_bayes": mixed.as_dict(),
        "observed_source_bayes": informed.as_dict(), "always_assume_fresh": assumed_fresh.as_dict(),
        "bayes_top1_gain_exact_fraction": str(mixed.accuracy - initial.accuracy),
        "bayes_log_gain_nats": conditional_mi,
        "bayes_brier_gain": float(posterior_shift), "excess_assume_fresh_log_risk_nats": misspecification_kl,
    }


def run():
    threshold = (A - B) * (1 - D) / (4 * (B * C - A * E) + A - B)
    grid = sorted({Q(i, 8) for i in range(7)} | {threshold})
    rows = [evaluate(f) for f in grid]
    # Two hand-calculated endpoints and the exact conflict tie.
    if (threshold != Q(9, 16) or rows[0]["bayes_brier_gain"] != 0
            or rows[grid.index(threshold)]["conflict_margin_before_uniform_prior"] != 0
            or rows[-1]["bayes_top1_gain_exact_fraction"] != "9/80"):
        raise AssertionError("Independent endpoint or threshold check failed")
    return {
        "parameters": {"states": 4, "prior": "uniform", "first_correct": str(A),
                       "fresh_correct": str(C), "copy_probability": str(D)},
        "method": "Exact rational enumeration of all 64 (truth,first,second) states per mixture; natural logs evaluated in float64.",
        "threshold_fresh_exact_fraction": str(threshold), "rows": rows,
    }


def portable_numbers(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, list):
        return [portable_numbers(x) for x in value]
    if isinstance(value, dict):
        return {k: portable_numbers(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true", help="compare recomputed results with the output file")
    args = parser.parse_args()
    result = portable_numbers(run())
    if args.check:
        if result != json.loads(args.output.read_text(encoding="utf-8")):
            raise SystemExit(f"Recomputed results differ from {args.output}")
        print(f"Verified {len(result['rows'])} exact mixtures against {args.output.name}.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
        print(f"Wrote {len(result['rows'])} exact mixtures to {args.output.name}.")


if __name__ == "__main__":
    main()
