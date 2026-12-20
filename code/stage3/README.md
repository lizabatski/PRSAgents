# Stage 3 · Run Qwen and random search

Qwen proposes and selects MoEPRS configurations. Python fits the models, enforces the budget and checks the selected model once on validation. Start with **one live development run** and review the conversation before running assessment replicates.

## 1. Check the environment

Run the commands below from the **PRSAgents repository root** in the team's Python environment. The example uses Bash, `shared_effects` and replicate 0. Substitute the designated development replicate if your allocation differs.

```bash
ollama list
python -c "import ollama, numpy, pandas, sklearn"
ls data/shared_effects/labels.npz results/stage1/shared_effects/rep_00/{target_scores.csv,source_weights.npz}
```

- If Ollama is unreachable, start `ollama serve` in another terminal on the same machine. The agent connects to `http://localhost:11434`.
- If the model is missing, run `ollama pull qwen3:8b`. The [team setup records](../../results/stage3/model_digest/) show model ID `500a1f067a9f`, Ollama `0.40.22` and Python client `0.6.5`. Check the ID against the one used for your run.
- For missing packages, run `python -m pip install -r requirements.txt`. For missing data, follow the [data download instructions](../../README.md#download-and-arrange-the-project).

### Shared training folds

Both controllers read [the same 40 CSVs](../../results/stage3/folds/), one per scenario and replicate. **No split generation is needed to run an experiment.** For example, [shared_effects/rep_00.csv](../../results/stage3/folds/shared_effects/rep_00.csv) lists each of the 2,000 training IDs exactly once. A row with `iid=0,fold=3` means the model predicts individual 0 in fold 3 after fitting on folds 1 and 2. Validation and test IDs stay outside these files.

The scripts look up each row by ID and stop on missing files, duplicate IDs, mismatched training sets or invalid fold counts. The `fold_file` field in both controllers' results identifies the CSV used.

To verify all assignments against the release and the original seed-0 split, run this from the repository root.

```bash
python code/stage3/folds.py
```

Only for recovery, add `--write-missing` to recreate absent files. Existing files are never overwritten. Use `--data /path/to/data` if the release is outside the repository.

## 2. Run the agent

Use a fresh output directory for each run. Reusing a directory overwrites files.

```bash
run_dir=results/stage3/development/shared_effects/rep_00
python code/stage3/qwen_prs_agent.py \
  --data data/shared_effects --replicate 0 \
  --model qwen3:8b --budget 12 --max-turns 24 \
  --out "$run_dir/qwen"
```

The agent uses `think=False` and temperature 0. Python automatically loads the matching Stage 1 export. If the score CSV is absent, the scripts fall back to the release VIPRS weights. Check `experts` in `cv_results.json` to confirm the source. You can also pass `--scores path/to/target_scores.csv` with `source_weights.npz` beside it.

## 3. Verify the live trace

Run this in the same terminal to print the hypotheses, model calls and decision.

```bash
python - "$run_dir/qwen/trace.json" <<'PY'
import json, sys
from pathlib import Path

trace = json.loads(Path(sys.argv[1]).read_text())
for key in ("model_digest", "offline_smoke", "model_calls", "evaluations_used",
            "proposed", "selected", "fallback", "validation_fallback", "error"):
    if key in trace:
        print(key, trace[key])
for message in trace["messages"]:
    for call in message.get("tool_calls", []):
        print(call["function"])
PY
```

Open `qwen/trace.json` and follow at least one complete decision in `messages`. Look for a hypothesis in `evaluate_variant`, the returned evidence, and a subsequent experiment or a justified `select_variant` call. Qwen can use `diagnose` and `history` to review previous results.

- **Successful live run** — `offline_smoke` and `fallback` are false, there is a successful experiment beyond the baseline, and Qwen explains its selection. It may deliberately keep Stage 2.
- **Agent fallback** — `fallback: true` means the agent did not make a selection. Check for an offline run, tool errors or the model turn limit. A prediction file alone cannot establish a live agent run.
- **Validation fallback** — `validation_fallback: true` means the proposed model had worse validation MSE and Python retained Stage 2. This is a valid outcome.

Keep the complete trace, including errors and fallbacks. The `--offline-smoke` option skips Qwen and only checks baseline fitting and export.

## 4. Run the matched comparison

For the Stage 3 comparison, run the seeded random controller on the same scenario and replicate.

```bash
python code/stage3/fixed_search.py data/shared_effects \
  --replicate 0 --budget 12 --out "$run_dir/random"
```

Check each controller against the saved CSV. No output means the IDs and folds match.

```bash
for controller in qwen random
do
  diff results/stage3/folds/shared_effects/rep_00.csv \
    <(cut -d, -f1,2 "$run_dir/$controller/oof_predictions.csv")
done
```

Before assessment, freeze the prompt, tools, candidate space, budget and selection rules. For each assigned run, change the scenario and replicate in **both** commands. The committed results use separate parent directories for Qwen and random search, shown below. Use a fresh output directory for reruns to preserve these records.

## Files and protocol

```text
PRSAgents/
├── code/stage3/
│   ├── README.md           This guide
│   ├── qwen_prs_agent.py   Qwen prompt, tool calls and trace
│   ├── cv_tools.py         Shared fitting, metrics and confirmation
│   ├── folds.py            Load and verify training folds
│   └── fixed_search.py     Seeded random search
├── moeprs.py               Model and nonlinear options
└── results/stage3/
    ├── folds/<scenario>/rep_<id>.csv
    ├── model_digest/       Environment and first-call records
    ├── development/shared_effects/rep_00/
    │   ├── qwen/
    │   └── random/
    ├── qwen_outputs/<scenario>/rep_<id>/qwen/
    └── fixed_search_output/<scenario>/rep_<id>/random/
```

| File in each controller's directory | Contents |
|---|---|
| `trace.json` (Qwen only) | Model settings, conversation, tool outputs, proposal and final decision |
| `cv_results.json` | Candidate metrics, validation confirmation, evaluation count, fits and runtime |
| `oof_predictions.csv` | 2,000 training IDs, fold assignments and out-of-fold predictions per successful candidate |
| `stage2_moe_predictions.csv` | 1,200 test predictions from the Stage 2 baseline |
| `selected_predictions.csv` | 1,200 test predictions from the confirmed model |
| `predictions.csv` (Qwen only) | Copy of `selected_predictions.csv` for compatibility |

Each controller can try **12 of 64 configurations**, including the Stage 2 baseline. A failed fit counts toward the budget. Repeated configurations reuse cached evidence.

| Parameter | Options | Stage 2 |
|---|---|---|
| Gate PCs | 2, 3, 5, 10 | 10 |
| Gate L2 penalty | 0.001, 0.01, 0.1, 1.0 | 0.01 |
| Gate | Linear or quadratic PC features | Linear |
| Expert | Linear or signed power with exponent 1.5 | Linear |

Each candidate uses the same three folds of the 2,000 training individuals, assigned by sorted ID and seed 0. Python fits genotype and score scaling on the fitting rows of each fold. The five source weights stay fixed. Qwen receives pooled out-of-fold metrics and diagnostics. Positive paired MSE gain means lower error than Stage 2.

After selection, Python fits the proposal and Stage 2 on all training rows and compares them once on the 800 validation individuals. It uses the retained training fit for test predictions. The instructor holds the test labels. See the [course Stage 3 guide](../../stages/STAGE3_OLLAMA.md) for the full evaluation requirements.
