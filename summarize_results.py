import argparse
import csv
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=str, default="./benchmark_results/all_runs.csv")
    args = parser.parse_args()

    grouped = defaultdict(list)
    with open(args.csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[row["run_tag"]].append(row)

    print(f"{'run_tag':<58} | {'tp(steps/s)':>11} | {'step(s)':>8} | {'gpu1_mem(MB)':>12} | {'pad':>6} | {'fwd_bwd(ms)':>11}")
    print("-" * 125)
    for tag, rows in grouped.items():
        r0 = next((r for r in rows if r["phys_gpu"] == "0"), rows[0])
        r1 = next((r for r in rows if r["phys_gpu"] == "1"), rows[-1])
        print(
            f"{tag:<58} | "
            f"{float(r1['throughput_steps_per_s']):>11.4f} | "
            f"{float(r1['mean_step_s']):>8.4f} | "
            f"{float(r1['peak_mem_mb']):>12.1f} | "
            f"{float(r1['pad_ratio']):>6.4f} | "
            f"{float(r1['train_fwd_bwd_ms']):>11.2f}"
        )


if __name__ == "__main__":
    main()