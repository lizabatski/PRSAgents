"""Summarize a Qwen MoEPRS agent run from its trace.json.

Usage:
    python summarize_trace.py qwen_agent_output/trace.json
    python summarize_trace.py qwen_agent_output/trace.json --csv experiments.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def fmt(x, digits=5):
    return f"{x:.{digits}g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def run_summary(t):
    print("=" * 72)
    print("RUN")
    print("=" * 72)
    for key in ("model", "model_digest", "scenario", "replicate", "evaluation_protocol",
                "budget", "evaluations_used", "max_turns", "model_calls", "seconds"):
        if key in t:
            print(f"{key:>20}: {fmt(t[key])}")
    print(f"{'offline smoke':>20}: {t.get('offline_smoke')}")
    print(f"{'turn-limit fallback':>20}: {t.get('fallback')}")
    proposed = (t.get("proposed") or {}).get("name")
    print(f"{'agent proposed':>20}: {proposed}")
    print(f"{'final selection':>20}: {t.get('selected')}")
    if t.get("validation_fallback"):
        print(f"{'':>20}  ! validation step replaced the agent's choice")
    if "error" in t:
        print(f"{'run error':>20}: {t['error']}")
    if t.get("proposed", {}).get("reason"):
        print("\nAgent's reason for selection:\n  " + t["proposed"]["reason"])
    if "confirmation" in t:
        print("\nValidation confirmation:")
        print(json.dumps(t["confirmation"], indent=2))


def experiments_table(t):
    rows = []
    for name, r in (t.get("experiments") or {}).items():
        rows.append({
            "name": name,
            "oof_mse": r.get("oof_mse"),
            "paired_mse_gain": r.get("paired_mse_gain"),
            "gain_se": r.get("conditional_gain_se"),
            "gain/se": (r["paired_mse_gain"] / r["conditional_gain_se"]
                        if r.get("paired_mse_gain") is not None and r.get("conditional_gain_se")
                        else None),
            "error": r.get("error"),
            "reason": r.get("reason"),
        })
    df = pd.DataFrame(rows)
    print("\n" + "=" * 72)
    print("EXPERIMENTS (in order tried; positive gain = lower error than Stage 2)")
    print("=" * 72)
    if df.empty:
        print("No experiments recorded.")
        return df
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(df.drop(columns="reason").to_string(index=False))
    ok = df[df.error.isna() & df.oof_mse.notna()]
    if not ok.empty:
        best = ok.loc[ok.oof_mse.idxmin()]
        print(f"\nLowest pooled OOF MSE: {best['name']} ({fmt(best.oof_mse)})")
    return df


def conversation(t, width=300):
    print("\n" + "=" * 72)
    print("CONVERSATION (agent text and tool calls, turn by turn)")
    print("=" * 72)
    turn = 0
    for m in t.get("messages", []):
        role = m.get("role")
        if role == "system":
            continue
        if role == "assistant":
            turn += 1
            print(f"\n--- Turn {turn} ---")
            if m.get("content"):
                print("Agent: " + m["content"].strip()[:width])
            for call in m.get("tool_calls") or []:
                fn = call.get("function", {})
                print(f"  -> {fn.get('name')}({json.dumps(fn.get('arguments', {}))[:width]})")
        elif role == "tool":
            try:
                feedback = json.loads(m.get("content", "{}"))
            except json.JSONDecodeError:
                feedback = {"result": m.get("content")}
            result = feedback.get("result", {})
            status = (f"ERROR: {result['error']}" if isinstance(result, dict) and "error" in result
                      else "ok")
            print(f"  <- {m.get('tool_name')}: {status} (remaining budget {feedback.get('remaining')})")
        elif role == "user" and turn > 0:
            print("  [nudge] " + str(m.get("content"))[:width])


def checks(t, df):
    print("\n" + "=" * 72)
    print("CHECKS")
    print("=" * 72)
    issues = []
    if t.get("offline_smoke"):
        issues.append("Offline smoke run: no LLM was used.")
    if t.get("fallback"):
        issues.append("Agent never selected a variant; Stage 2 baseline used.")
    if t.get("evaluations_used", 0) <= 1 and t.get("budget", 0) > 1:
        issues.append("No candidate beyond the baseline was evaluated.")
    if t.get("validation_fallback"):
        issues.append("Validation confirmation overrode the agent's choice.")
    if not df.empty and df.error.notna().any():
        issues.append(f"{int(df.error.notna().sum())} experiment(s) failed; see the error column.")
    n_tool_errors = sum(
        1 for m in t.get("messages", []) if m.get("role") == "tool"
        and '"error"' in m.get("content", ""))
    if n_tool_errors:
        issues.append(f"{n_tool_errors} tool call(s) returned errors (bad arguments, names or budget).")
    proposed = (t.get("proposed") or {}).get("name")
    if not df.empty and proposed in set(df.name):
        ok = df[df.error.isna() & df.oof_mse.notna()]
        if not ok.empty and proposed != ok.loc[ok.oof_mse.idxmin(), "name"]:
            issues.append("Agent did not pick the lowest-OOF-MSE variant; read its reason.")
    print("\n".join(f"- {i}" for i in issues) if issues else "- No issues found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--csv", type=Path, help="Optionally save the experiments table")
    args = parser.parse_args()
    t = json.loads(args.trace.read_text())
    run_summary(t)
    df = experiments_table(t)
    conversation(t)
    checks(t, df)
    if args.csv and not df.empty:
        df.to_csv(args.csv, index=False)
        print(f"\nSaved experiments table to {args.csv}")


if __name__ == "__main__":
    main()