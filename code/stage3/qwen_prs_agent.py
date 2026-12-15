"""Refine fixed-expert MoEPRS with local Qwen and three-fold training CV."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys
import time

from cv_tools import MAX_BUDGET, make_evaluator


PROMPT = """You refine MoEPRS with fixed VIPRS experts, a PC-only softmax gate and
global covariates. Use the tools to investigate one hypothesis at a time. Explain
what you learned before proposing the next experiment. Start by testing a change
motivated by the baseline diagnostics. Use the same three training folds throughout.
Positive paired MSE gain means lower error than Stage 2. The SE is descriptive,
conditional on the fitted predictions. Inspect fold stability and low-to-high PC1
tercile gains. Residual correlation with genetic score times PC1 suggests a gate
change more directly than PC1 alone. Curvature against the genetic score suggests
trying a power expert. Try a nonlinear option when justified.
Select the successful variant with lowest pooled OOF MSE or retain Stage 2 if
the gain is too uncertain. Explain the evidence and uncertainty in select_variant.
You may stop early. When no evaluations remain, call select_variant immediately.
Validation and test data are unavailable during search."""

OPTIONS = {"temperature": 0, "num_predict": 2048, "num_ctx": 16384}


def run_agent(evaluator, client, model, max_turns, out):
    """Only training evidence is exposed through these four registered tools."""
    out.mkdir(parents=True, exist_ok=True)
    selected = None

    def evaluate_variant(n_pc: int, l2_gate: float, gate: str, expert: str, reason: str) -> dict:
        """Test one hypothesis using three-fold CV and return pooled diagnostics.

        Args:
            n_pc: Number of PCs, one of 2, 3, 5, 10.
            l2_gate: Penalty, one of 0.001, 0.01, 0.1, 1.0.
            gate: linear or quadratic.
            expert: linear or power.
            reason: Hypothesis motivated by previous evidence.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Provide an experimental hypothesis")
        return evaluator.evaluate(n_pc, l2_gate, gate, expert, reason)

    def diagnose(name: str) -> dict:
        """Read cached OOF diagnostics for an experiment without spending budget.

        Args:
            name: Exact name of the evaluated configuration.
        """
        return evaluator.records[name]

    def history() -> list:
        """Review earlier hypotheses, errors and pooled OOF results."""
        fields = ("name", "reason", "oof_mse", "paired_mse_gain", "conditional_gain_se", "error")
        return [{k: r[k] for k in fields if k in r} for r in evaluator.records.values()]

    def select_variant(name: str, reason: str) -> dict:
        """Finish the search by choosing a successfully evaluated model.

        Args:
            name: Exact name returned by the evaluator, including the baseline if preferred.
            reason: Evidence and uncertainty supporting this decision.
        """
        nonlocal selected
        if name not in evaluator.predictions or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Choose a successful evaluation and justify it")
        selected = {"name": name, "reason": reason}
        return selected

    tools = {fn.__name__: fn for fn in (evaluate_variant, diagnose, history, select_variant)}
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": "Stage 2 baseline and remaining budget\n" +
         json.dumps(evaluator.history())},
    ]
    trace = {
        "model": model, "offline_smoke": client is None, "think": False, "options": OPTIONS,
        "scenario": evaluator.d.scenario, "replicate": evaluator.d.replicate,
        "evaluation_protocol": "three-fold training CV, then one validation confirmation",
        "fold_file": evaluator.fold_file, "fold_seed": evaluator.seed,
        "budget": evaluator.budget, "max_turns": max_turns,
        "model_calls": 0, "messages": messages, "experiments": evaluator.records,
    }
    trace_path = out / "trace.json"
    if client is not None:
        trace["model_digest"] = next((m.digest for m in client.list().models if m.model == model), None)
        for _ in range(max_turns):
            trace["model_calls"] += 1
            try:
                reply = client.chat(model=model, messages=messages, tools=list(tools.values()),
                                    think=False, options=OPTIONS).message
            except Exception as exc:
                trace["error"] = str(exc)
                trace_path.write_text(json.dumps(trace, indent=2))
                raise
            messages.append(reply.model_dump(exclude_none=True))
            if reply.content:
                print(reply.content, flush=True)
            for call in reply.tool_calls or []:
                fn = call.function
                try:
                    if selected is not None:
                        raise ValueError("Selection already made, search closed")
                    result = tools[fn.name](**fn.arguments)
                except Exception as exc:
                    result = {"error": str(exc)}
                feedback = {"result": result, "remaining": evaluator.budget - evaluator.used}
                print(fn.name, json.dumps(feedback), flush=True)
                messages.append({"role": "tool", "tool_name": fn.name, "content": json.dumps(feedback)})
            if selected is not None:
                break
            if not reply.tool_calls:
                messages.append({"role": "user", "content": "Call a tool or select_variant now."})
            trace_path.write_text(json.dumps(trace, indent=2))

    trace["fallback"] = selected is None
    if selected is None:
        reason = "Offline baseline check" if client is None else "Turn limit reached without selection"
        selected = {"name": evaluator.baseline_name, "reason": reason}
        print(f"Using Stage 2 baseline. {reason}", flush=True)
    trace.update(proposed=selected, evaluations_used=evaluator.used)
    trace_path.write_text(json.dumps(trace, indent=2))
    # No further model calls are possible after validation is opened.
    results = evaluator.finalize(selected["name"], out)
    trace.update(selected=results["selected"], confirmation=results["confirmation"],
                 validation_fallback=results["selected"] != selected["name"],
                 fit_attempts=results["fit_attempts"], seconds=time.monotonic() - evaluator.started)
    trace_path.write_text(json.dumps(trace, indent=2))
    # Keep the original Qwen export name for existing consumers.
    copyfile(out / "selected_predictions.csv", out / "predictions.csv")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--data", type=Path, default=Path("data/shared_effects"))
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--scores", help="Stage 1 target_scores.csv beside source_weights.npz")
    parser.add_argument("--budget", type=int, default=MAX_BUDGET, choices=range(1, MAX_BUDGET + 1))
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("qwen_agent_output"))
    parser.add_argument("--offline-smoke", action="store_true", help="Test CV and export without an LLM")
    args = parser.parse_args()
    if args.max_turns < 1:
        parser.error("max-turns must be positive")
    client = None
    if not args.offline_smoke:
        from ollama import Client
        client = Client(host="http://localhost:11434", timeout=300)
    evaluator = make_evaluator(args.project / args.data, args.replicate, args.scores, args.budget)
    results = run_agent(evaluator, client, args.model, args.max_turns, args.out)
    print("Selected", results["selected"], "in", args.out.resolve())
    if client is not None and evaluator.used == 1 and args.budget > 1:
        sys.exit("No new candidate was tried. Inspect trace.json before using this run.")


if __name__ == "__main__":
    main()
