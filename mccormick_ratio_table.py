#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

from mccormick_compare import DEFAULT_SEED, compare_instance, find_instance_for_subcase, stable_subcase_hash


DEFAULT_N = [3, 4, 5, 6, 7, 8]
DEFAULT_SUBCASES = ["4a", "4b", "6i-a", "6i-b", "6ii-a", "6ii-b", "convex-sdp"]


def shifted_geometric_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return math.exp(sum(math.log1p(v) for v in values) / len(values)) - 1.0


def format_number(value: Optional[float], digits: int) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def sample_cell(n: int, subcase: str, per: int, base_seed: int, max_attempts: int) -> Dict[str, Any]:
    ratios: List[float] = []
    rows: List[Dict[str, Any]] = []
    attempts = 0
    while len(ratios) < per and attempts < max_attempts:
        attempts += 1
        seed = base_seed + 100000 * n + 1000 * stable_subcase_hash(subcase) + attempts
        rng = np.random.default_rng(seed)
        inst = find_instance_for_subcase(n, subcase, rng, source_seed=seed)
        if inst is None:
            continue
        row = compare_instance(inst)
        rho = row.get("rho")
        if rho is None:
            continue
        rho = float(rho)
        ratios.append(rho)
        rows.append({"trial": len(ratios) - 1, "seed": seed, **row})
        print(f"[n={n} subcase={subcase} k={len(ratios) - 1}] rho = {rho:.6f}")

    return {
        "n": n,
        "subcase": subcase,
        "base_seed": base_seed,
        "attempts": attempts,
        "target_samples": per,
        "accepted_samples": len(ratios),
        "ratios": ratios,
        "shifted_geometric_mean": shifted_geometric_mean(ratios),
        "rows": rows,
    }


def build_table(results: List[Dict[str, Any]], n_values: List[int], subcases: List[str], digits: int) -> str:
    by_key = {(row["n"], row["subcase"]): row for row in results}
    col_spec = "r" + "r" * len(subcases)
    headers = [str(idx + 1) for idx in range(len(subcases))]
    lines = [
        "\\begin{tabular}{" + col_spec + "}",
        "\\toprule",
        "$n$ & " + " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for n in n_values:
        entries = []
        for subcase in subcases:
            row = by_key.get((n, subcase))
            value = None if row is None else row["shifted_geometric_mean"]
            entries.append(format_number(value, digits))
        lines.append(f"{n} & " + " & ".join(entries) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    root = os.path.dirname(__file__)
    parser = argparse.ArgumentParser(description="Generate shifted-geometric-mean rho table for projected RLT comparisons.")
    parser.add_argument("--n", type=int, nargs="+", default=DEFAULT_N)
    parser.add_argument("--subcases", nargs="+", default=DEFAULT_SUBCASES)
    parser.add_argument("--per", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-attempts", type=int, default=400)
    parser.add_argument("--digits", type=int, default=4)
    parser.add_argument("--tex-out", default=os.path.join(root, "results_ratio_table.tex"))
    parser.add_argument("--json-out", default=os.path.join(root, "results_ratio_table.json"))
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []
    for n in args.n:
        for subcase in args.subcases:
            cell = sample_cell(n, subcase, args.per, args.seed, args.max_attempts)
            if cell["accepted_samples"] < args.per:
                print(
                    f"[n={n} subcase={subcase}] only accepted "
                    f"{cell['accepted_samples']}/{args.per} after {cell['attempts']} attempts"
                )
            results.append(cell)

    table = build_table(results, args.n, args.subcases, args.digits)
    with open(args.tex_out, "w", encoding="utf-8") as f:
        f.write(table)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + table)
    print(f"Wrote {args.tex_out}")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
