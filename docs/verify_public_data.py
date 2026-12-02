"""Independently verify published raw data without private manifests or inference."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def close(actual, expected):
    if not math.isclose(actual, float(expected), rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Raw data statistic differs from approved summary")


def main():
    index = json.loads((ROOT / "docs/public_dataset_index.json").read_text())
    with (ROOT / "analysis/m8_1/final/per_run_statistics.csv").open(newline="") as stream:
        summaries = {r["run_id"]: r for r in csv.DictReader(stream)}
    runs = index["runs"]
    if len(runs) != 81 or len({r["run_id"] for r in runs}) != 81:
        raise ValueError("Expected 81 unique official runs")
    groups, total = {}, 0
    for run in runs:
        path = (ROOT / run["csv"]).resolve()
        if not path.is_relative_to(ROOT) or path.suffix != ".csv":
            raise ValueError("Unsafe dataset path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["sha256"]:
            raise ValueError("CSV hash mismatch")
        with path.open(newline="") as stream:
            samples = [(int(r["key"]), float(r["value"]))
                       for r in csv.DictReader(stream) if r["record_type"] == "sample"]
        if [i for i, _ in samples] != list(range(1, 101)):
            raise ValueError("Sample ordering or count mismatch")
        values = [v for _, v in samples]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Invalid latency")
        r = summaries[run["run_id"]]
        for key, value in (
            ("mean_ms", statistics.mean(values) * 1000),
            ("median_ms", statistics.median(values) * 1000),
            ("sample_sd_ms", statistics.stdev(values) * 1000),
            ("min_ms", min(values) * 1000), ("max_ms", max(values) * 1000),
            ("throughput_images_s", 100 * int(r["batch"]) / sum(values)),
        ):
            close(value, r[key])
        groups.setdefault(run["config"], []).append(run["block"])
        total += len(values)
    if len(groups) != 27 or any(sorted(blocks) != [1, 2, 3] for blocks in groups.values()):
        raise ValueError("Replication membership mismatch")
    print(f"PASS: 81 run hashes, 27 configurations, {total} ordered samples and per-run statistics.")


if __name__ == "__main__":
    main()
