"""Seeded random search using the same Stage 3 folds and confirmation as Qwen."""
import argparse
import random

from cv_tools import MAX_BUDGET, configurations, make_evaluator


def run_search(tool, out):
    configs = configurations()
    random.Random(0).shuffle(configs)
    for config in configs:
        if tool.used >= tool.budget:
            break
        print(tool.evaluate(**config, reason="Fixed seeded random order"))
    best = min(tool.predictions, key=lambda name: tool.records[name]["oof_mse"])
    return tool.finalize(best, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default="data/shared_effects")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--budget", type=int, default=MAX_BUDGET, choices=range(1, MAX_BUDGET + 1))
    parser.add_argument("--scores", help="Stage 1 target_scores.csv beside source_weights.npz")
    parser.add_argument("--out", default="outputs/fixed_search")
    args = parser.parse_args()
    evaluator = make_evaluator(args.data, args.replicate, args.scores, args.budget)
    result = run_search(evaluator, args.out)
    print("Selected", result["selected"])
