"""Reproduce the CTTC paired session analysis using the Python standard library.

Run without arguments for the offline analysis. To verify the reduction against
the original packet records, supply the raw CSV using --packets PATH (or -).
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COUNTS = ROOT / "data" / "cttc_session_counts.csv"
RESULT = ROOT / "results" / "cttc.json"
COMMIT = "1887aee6de9649bc0dd8a4f05fe3c4542f3f6d77"
BLOB = "ff576d61358aa01884b5e0e7a682ac5c5128026c"
UPSTREAM = "https://github.com/20171806011/EM-FloatFormer"
DIRECTORY = "research/realdata_cttc_qpsk"
CSV_PATH = DIRECTORY + "/results/per_packet_test_original.csv"
ARMS = {
    "b1": "B1_hard_select",
    "b2": "B2_linear_fusion_plugin",
    "b3": "B3_mixture_likelihood",
}
NMSE_SCALE = 10**9  # Smallest unit needed for the decimal values in the CSV.
COLUMNS = [
    "capture_id", "freq_mhz", "nom_snr_db", "packets", "payload_symbols",
    *(arm + "_errors" for arm in ARMS),
    *(arm + "_sum_ref_nmse_nanounits" for arm in ARMS),
    "b3_vs_b2_packets_fewer_errors", "b3_vs_b2_packets_equal_errors",
    "b3_vs_b2_packets_more_errors", "b3_vs_b2_packets_equal_ref_nmse",
]


def extract_sessions(raw):
    """Verify Git's byte-exact blob identifier before grouping paired packets."""
    signature = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    if hashlib.sha1(signature + raw).hexdigest() != BLOB:
        raise ValueError("Packet CSV differs from the pinned Git blob. Use original bytes.")
    paired = defaultdict(dict)
    for packet in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        method = packet["method"]
        if method not in ARMS.values():
            continue
        measurements = paired[packet["unit_id"]]
        if method in measurements or packet["success"] != "True":
            raise ValueError("Non-unique or unsuccessful packet reading")
        measurements[method] = packet

    sessions = {}
    for records in paired.values():
        if set(records) != set(ARMS.values()):
            raise ValueError("Unmatched packet")
        descriptors = {
            (r["capture_id"], int(r["freq_mhz"]), int(r["nom_snr_db"]),
             int(r["payload_n_syms"])) for r in records.values()
        }
        if len(descriptors) != 1:
            raise ValueError("Packet metadata differ across arms")
        capture, frequency, snr, symbols = descriptors.pop()
        if capture not in sessions:
            sessions[capture] = dict.fromkeys(COLUMNS, 0)
            sessions[capture].update(capture_id=capture, freq_mhz=frequency, nom_snr_db=snr)
        row = sessions[capture]
        row["packets"] += 1
        row["payload_symbols"] += symbols
        for arm, name in ARMS.items():
            rec = records[name]
            row[arm + "_errors"] += int(rec["payload_sym_errors"])
            units = Decimal(rec["holdout_ref_nmse"]) * NMSE_SCALE
            if units != int(units):
                raise ValueError("Insufficient precision for the stored NMSE values")
            row[arm + "_sum_ref_nmse_nanounits"] += int(units)
        b2, b3 = records[ARMS["b2"]], records[ARMS["b3"]]
        diff = int(b2["payload_sym_errors"]) - int(b3["payload_sym_errors"])
        direction = "fewer" if diff > 0 else "more" if diff < 0 else "equal"
        row["b3_vs_b2_packets_" + direction + "_errors"] += 1
        row["b3_vs_b2_packets_equal_ref_nmse"] += (
            Decimal(b2["holdout_ref_nmse"]) == Decimal(b3["holdout_ref_nmse"])
        )
    return [sessions[k] for k in sorted(sessions)]


def read_sessions():
    with COUNTS.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected columns in the local session table")
        return [{k: v if k == "capture_id" else int(v) for k, v in row.items()}
                for row in reader]


def aggregate(rows):
    packets = sum(r["packets"] for r in rows)
    symbols = sum(r["payload_symbols"] for r in rows)
    errors = {arm: sum(r[arm + "_errors"] for r in rows) for arm in ARMS}
    return {
        "packets": packets, "symbols": symbols, "symbol_errors": errors,
        "ser": {arm: n / symbols for arm, n in errors.items()},
        "b2_errors_minus_b3_errors": errors["b2"] - errors["b3"],
        "mean_packet_heldout_ref_nmse_from_published_csv": {
            arm: sum(r[arm + "_sum_ref_nmse_nanounits"] for r in rows) / (NMSE_SCALE * packets)
            for arm in ARMS
        },
    }


def comparison(rows, baseline, candidate):
    # All nine sessions have the same denominator, so integer error differences
    # give the exact permutation order for the mean paired session SER change.
    differences = {r["capture_id"]: r[baseline + "_errors"] - r[candidate + "_errors"]
                   for r in rows}
    values = list(differences.values())
    observed = sum(values)
    extreme = sum(
        abs(sum(sign * value for sign, value in zip(signs, values))) >= abs(observed)
        for signs in itertools.product((-1, 1), repeat=len(rows))
    )
    states = 2**len(rows)
    return {
        "symbol_errors_prevented_by_candidate": differences,
        "net_symbol_errors_prevented": observed,
        "ser_reduction_percentage_points": 100 * observed / sum(r["payload_symbols"] for r in rows),
        "session_wins_ties_losses": [
            sum(x > 0 for x in values), sum(x == 0 for x in values), sum(x < 0 for x in values)
        ],
        "sign_flips_at_least_as_extreme": extreme, "sign_flip_states": states,
        "exact_two_sided_sign_flip_p": extreme / states,
    }


def analyze(rows):
    if (len({r["capture_id"] for r in rows}) != 9 or len(rows) != 9
            or {(r["packets"], r["payload_symbols"]) for r in rows} != {(160, 36800)}):
        raise ValueError("Expected nine equal-sized captures of 160 packets and 36,800 symbols")
    by_snr = {str(s): aggregate([r for r in rows if r["nom_snr_db"] == s])
              for s in sorted({r["nom_snr_db"] for r in rows})}
    return {
        "source": {
            "study": "CTTC indoor QPSK, original measured waveform track",
            "capture_dataset_doi": "https://doi.org/10.5281/zenodo.4895133",
            "repository": UPSTREAM, "commit": COMMIT,
            "packet_csv_git_blob_sha1": BLOB, "packet_csv_path": CSV_PATH,
            "packet_csv_url": f"{UPSTREAM}/blob/{COMMIT}/{CSV_PATH}",
            "raw_packet_csv_url": f"https://raw.githubusercontent.com/20171806011/EM-FloatFormer/{COMMIT}/{CSV_PATH}",
            "upstream_summary_url": f"{UPSTREAM}/blob/{COMMIT}/{DIRECTORY}/results/full_results_summary.json",
            "upstream_protocol_url": f"{UPSTREAM}/blob/{COMMIT}/{DIRECTORY}/PROTOCOL.md",
        },
        "arms": ARMS,
        "method": "Two-sided paired sign flip of equal-weight session mean SER differences. "
                  "All 512 sign vectors include ties. Positive differences favor the candidate. "
                  "NMSE means use the decimals printed in the published per-packet CSV.",
        "overall": aggregate(rows),
        "by_nominal_snr_db": by_snr,
        "paired_sessions": {
            f"{b}_vs_{a}": comparison(rows, a, b)
            for a, b in itertools.combinations(ARMS, 2)
        },
        "b3_vs_b2_packet_counts": {
            k.removeprefix("b3_vs_b2_packets_"): sum(r[k] for r in rows)
            for k in COLUMNS if k.startswith("b3_vs_b2_packets_")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", help="Pinned upstream packet CSV path or '-' for original bytes on stdin")
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    rows = read_sessions()
    if args.packets:
        raw = sys.stdin.buffer.read() if args.packets == "-" else Path(args.packets).read_bytes()
        if extract_sessions(raw) != rows:
            raise ValueError("Pinned packet CSV reduction differs from the bundled session table")
    result = analyze(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(f"{len(rows)} captures, {result['overall']['packets']} matched packets; results in {args.output}")


if __name__ == "__main__":
    main()
