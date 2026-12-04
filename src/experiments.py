"""
Run every experiment of the proposal: the main run of each model and Scenarios 1-6.

Main runs (default settings: Adam, learning rate 2e-4, batch size 16, 30 epochs):

| key        | base config                    | method   |
| ---------- | ------------------------------ | -------- |
| `baseline` | configs/baseline.yaml          | Baseline |
| `unet`     | configs/e2_unet_resnet18.yaml  | Method 1 |
| `pix2pix`  | configs/m2_pix2pix.yaml        | Method 2 |
| `palette`  | configs/m3_palette.yaml        | Method 3 |

Scenarios change exactly one setting of a main run:

| # | key              | setting                 | values                  | models        |
| - | ---------------- | ----------------------- | ----------------------- | ------------- |
| 1 | `lr`             | training.lr             | 1e-3, 2e-4, 1e-4        | all           |
| 2 | `batch_size`     | training.batch_size     | 8, 16, 32               | all           |
| 3 | `optimizer`      | training.optimizer      | adam, adamw, sgd        | all           |
| 4 | `epochs`         | training.epochs         | 20, 30, 50              | all           |
| 5 | `l1_weight`      | training.l1_weight      | 10, 50, 100             | pix2pix       |
| 6 | `sampling_steps` | model.sampling_steps    | 50, 100, 250            | palette       |

A value equal to the default is the main run itself, so it is not trained twice.
Scenario 6 only changes inference, so it re-tests the trained Palette checkpoint (`--eval-only`).
The 50-epoch run of Scenario 4 continues from the finished 30-epoch main run instead of starting over:
there is no learning-rate schedule, so epochs 31-50 are the same as in a 50-epoch run from scratch.

How runs are executed
---------------------
For every run a config is written to configs/generated/<run>.yaml and `python -m src.train` is called.
- Finished runs (summary with FID and a checkpoint) are skipped, so the command can be repeated.
- Interrupted runs continue from checkpoints/<run>_last.pt (`--resume`).
- A failing run (e.g. out of GPU memory) is reported and the next run starts.

Usage
-----
    python -m src.experiments --dry-run                         # list all runs and their status
    python -m src.experiments                                   # run everything
    python -m src.experiments --models pix2pix --scenarios main l1_weight
    python -m src.experiments --plan plan.json --set data.num_workers=2
    python -m src.experiments --report                          # write scenario tables and plots
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import yaml

CONFIG_DIR = Path("configs")
GENERATED_DIR = CONFIG_DIR / "generated"
CHECKPOINT_DIR = Path("checkpoints")
HISTORY_DIR = Path("results/history")
SUMMARY_CSV = Path("results/metrics_summary.csv")
PLOT_DIR = Path("results/plots")

MODELS: Dict[str, Path] = {
    "baseline": CONFIG_DIR / "baseline.yaml",
    "unet": CONFIG_DIR / "e2_unet_resnet18.yaml",
    "pix2pix": CONFIG_DIR / "m2_pix2pix.yaml",
    "palette": CONFIG_DIR / "m3_palette.yaml",
}
MODEL_LABELS = {
    "baseline": "Baseline (CNN AE)",
    "unet": "M1: U-Net ResNet-18",
    "pix2pix": "M2: Pix2Pix",
    "palette": "M3: Palette",
}
# `model.name` in a config -> model key above.
MODEL_KEYS = {"baseline_ae": "baseline", "unet_resnet18": "unet", "pix2pix": "pix2pix", "palette": "palette"}


@dataclass(frozen=True)
class Scenario:
    number: int
    title: str
    section: str                     # "training" or "model"
    field: str                       # config key inside that section, also the summary column
    values: Tuple[Any, ...]
    models: Optional[Tuple[str, ...]] = None  # None: every model
    eval_only: bool = False

    def applies_to(self, model: str) -> bool:
        return self.models is None or model in self.models


SCENARIOS: Dict[str, Scenario] = {
    "lr": Scenario(1, "Learning rate", "training", "lr", (1e-3, 2e-4, 1e-4)),
    "batch_size": Scenario(2, "Batch size", "training", "batch_size", (8, 16, 32)),
    "optimizer": Scenario(3, "Optimizer", "training", "optimizer", ("adam", "adamw", "sgd")),
    "epochs": Scenario(4, "Number of epochs", "training", "epochs", (20, 30, 50)),
    "l1_weight": Scenario(5, "L1 weight (Pix2Pix)", "training", "l1_weight", (10, 50, 100), models=("pix2pix",)),
    "sampling_steps": Scenario(
        6, "DDIM sampling steps (Palette)", "model", "sampling_steps", (50, 100, 250), models=("palette",), eval_only=True
    ),
}

# Everything in the proposal: {scenario: [models]}. See `run_order` for the order runs execute in.
FULL_PLAN: Dict[str, List[str]] = {
    "main": ["baseline", "unet", "pix2pix", "palette"],
    "l1_weight": ["pix2pix"],
    "sampling_steps": ["palette"],
    "lr": ["baseline", "unet", "pix2pix", "palette"],
    "batch_size": ["baseline", "unet", "pix2pix", "palette"],
    "optimizer": ["baseline", "unet", "pix2pix", "palette"],
    "epochs": ["baseline", "unet", "pix2pix", "palette"],
}


# ---------------------------------------------------------------------------
# Naming and configs
# ---------------------------------------------------------------------------

def format_value(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def scenario_run_name(base_name: str, scenario: str, value: Any) -> str:
    """e.g. ("e2_unet_resnet18", "lr", 0.001) -> "e2_unet_resnet18__lr_0.001"."""
    return f"{base_name}__{scenario}_{format_value(value)}"


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_overrides(pairs: Sequence[str]) -> Dict[str, Any]:
    """["data.num_workers=2", "training.use_amp=false"] -> {"data.num_workers": 2, "training.use_amp": False}."""
    overrides = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or "." not in key:
            raise ValueError(f"Override must look like section.key=value, got: {pair}")
        overrides[key] = yaml.safe_load(raw)
    return overrides


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    for dotted, value in overrides.items():
        section, key = dotted.split(".", 1)
        cfg.setdefault(section, {})[key] = value


def main_config(model: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_yaml(MODELS[model])
    apply_overrides(cfg, overrides)
    cfg["scenario"] = "main"
    return cfg


def default_value(cfg: Dict[str, Any], scenario: Scenario) -> Any:
    fallback = {"l1_weight": 100, "sampling_steps": 50}.get(scenario.field)
    return cfg[scenario.section].get(scenario.field, fallback)


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)))
    return str(a).lower() == str(b).lower()


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

@dataclass
class Run:
    name: str                 # results name (and checkpoint name for training runs)
    model: str                # key in MODELS
    scenario: str             # "main" or a key in SCENARIOS
    value: Any                # scenario value (None for main runs)
    config: Dict[str, Any]
    eval_only: bool = False

    @property
    def base_name(self) -> str:
        return self.config["experiment_name"] if self.scenario == "main" else self.config["base_experiment"]

    @property
    def config_path(self) -> Path:
        name = self.base_name if self.eval_only else self.name
        return GENERATED_DIR / f"{name}.yaml"

    @property
    def epochs(self) -> int:
        return int(self.config["training"]["epochs"])


def plan_runs(plan: Dict[str, List[str]], overrides: Dict[str, Any]) -> List[Run]:
    """Expand {scenario: [models]} into the ordered list of runs, skipping duplicates of main runs."""
    runs: List[Run] = []
    for scenario_key, models in plan.items():
        for model in models:
            if model not in MODELS:
                raise ValueError(f"Unknown model '{model}'. Choose from {list(MODELS)}")
            base = main_config(model, overrides)
            if scenario_key == "main":
                runs.append(Run(base["experiment_name"], model, "main", None, base))
                continue

            scenario = SCENARIOS[scenario_key]
            if not scenario.applies_to(model):
                continue
            for value in scenario.values:
                if same_value(value, default_value(base, scenario)):
                    continue  # this is the main run
                if scenario.eval_only:
                    cfg = copy.deepcopy(base)
                    cfg["base_experiment"] = base["experiment_name"]
                    name = scenario_run_name(base["experiment_name"], scenario_key, value)
                    runs.append(Run(name, model, scenario_key, value, cfg, eval_only=True))
                    continue
                cfg = copy.deepcopy(base)
                name = scenario_run_name(base["experiment_name"], scenario_key, value)
                cfg[scenario.section][scenario.field] = value
                cfg["experiment_name"] = name
                cfg["base_experiment"] = base["experiment_name"]
                cfg["scenario"] = scenario_key
                cfg["description"] = f"Scenario {scenario.number} ({scenario.title}) on {base['experiment_name']}: {scenario.field} = {format_value(value)}"
                runs.append(Run(name, model, scenario_key, value, cfg))
    return sorted(runs, key=run_order)


def run_order(run: Run) -> int:
    """
    Execution stage of a run (stable sort keeps the plan order inside a stage):
    0. main runs, because scenario runs reuse or continue them,
    1. model-specific Scenarios 5 and 6 (few runs),
    2. Scenarios 1-4 for the faster models,
    3. Scenarios 1-4 for Palette, the slowest model, so everything else is finished first.
    """
    if run.scenario == "main":
        return 0
    if SCENARIOS[run.scenario].models is not None:
        return 1
    return 3 if run.model == "palette" else 2


def read_summary(name: str) -> Dict[str, Any]:
    path = HISTORY_DIR / f"{name}_summary.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_status(run: Run) -> str:
    """'done', 'partial' (can resume), or 'todo'."""
    summary = read_summary(run.name)
    finished = "test_fid" in summary and (run.eval_only or (
        (CHECKPOINT_DIR / f"{run.name}_best.pt").exists() and int(summary.get("epochs", -1)) == run.epochs
    ))
    if finished:
        return "done"
    if not run.eval_only and (CHECKPOINT_DIR / f"{run.name}_last.pt").exists():
        return "partial"
    return "todo"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def write_config(run: Run) -> Path:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = run.config
    with open(run.config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run.config_path


def warm_start_from_main(run: Run) -> None:
    """
    Scenario 4, more epochs than the main run: copy the finished main run's checkpoints so this run
    resumes at epoch 31 instead of repeating epochs 1-30.
    """
    if run.scenario != "epochs" or (CHECKPOINT_DIR / f"{run.name}_last.pt").exists():
        return
    base_last = CHECKPOINT_DIR / f"{run.base_name}_last.pt"
    base_best = CHECKPOINT_DIR / f"{run.base_name}_best.pt"
    base_epochs = int(read_summary(run.base_name).get("epochs", -1))
    if not (base_last.exists() and base_best.exists()) or not 0 < base_epochs < run.epochs:
        return
    shutil.copyfile(base_last, CHECKPOINT_DIR / f"{run.name}_last.pt")
    shutil.copyfile(base_best, CHECKPOINT_DIR / f"{run.name}_best.pt")
    print(f"[PLAN] {run.name}: continuing from the finished {base_epochs}-epoch run {run.base_name}")


def train_command(run: Run) -> List[str]:
    command = [sys.executable, "-u", "-m", "src.train", "--config", str(run.config_path)]
    if run.eval_only:
        return command + ["--eval-only", "--sampling-steps", str(run.value)]
    return command + ["--resume"]


def stream(command: List[str]) -> int:
    """Run a command and print its output line by line (so it shows up live in Colab)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on characters the console cannot show
    env ={**os.environ, "PYTHONIOENCODING": "utf-8"}
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def describe(run: Run) -> str:
    if run.scenario == "main":
        return f"{MODEL_LABELS[run.model]} main run"
    scenario = SCENARIOS[run.scenario]
    return f"{MODEL_LABELS[run.model]} | S{scenario.number} {scenario.title} = {format_value(run.value)}"


def print_plan(runs: List[Run]) -> None:
    print(f"{'#':>3}  {'status':8}  {'epochs':>6}  run")
    for i, run in enumerate(runs, 1):
        epochs = "eval" if run.eval_only else str(run.epochs)
        print(f"{i:>3}  {run_status(run):8}  {epochs:>6}  {run.name}  ({describe(run)})")
    counts = pd.Series([run_status(r) for r in runs]).value_counts().to_dict()
    print(f"\n{len(runs)} runs: " + ", ".join(f"{n} {s}" for s, n in counts.items()))


def execute(runs: List[Run], keep_last: bool = False) -> Dict[str, List[str]]:
    """Run every unfinished run in order. Returns {'done': [...], 'skipped': [...], 'failed': [...]}."""
    outcome: Dict[str, List[str]] = {"done": [], "skipped": [], "failed": []}
    for i, run in enumerate(runs, 1):
        header = f"[{i}/{len(runs)}] {run.name} — {describe(run)}"
        write_config(run)  # also for finished runs: src.evaluate reads configs/generated/ in a new session
        if run_status(run) == "done":
            print(f"{header}: already finished, skipping")
            outcome["skipped"].append(run.name)
            continue

        print("\n" + "#" * 80 + f"\n{header}\n" + "#" * 80, flush=True)
        warm_start_from_main(run)
        code = stream(train_command(run))
        if code != 0 or run_status(run) != "done":
            print(f"[PLAN] {run.name} FAILED (exit code {code}); continuing with the next run")
            outcome["failed"].append(run.name)
            continue

        outcome["done"].append(run.name)
        last = CHECKPOINT_DIR / f"{run.name}_last.pt"
        if run.scenario != "main" and not keep_last and last.exists():
            last.unlink()  # finished scenario runs only need the selected checkpoint; saves Drive space

    print("\n" + "=" * 80)
    for key in ("done", "skipped", "failed"):
        print(f"{key:8}: {len(outcome[key])} {outcome[key] if key == 'failed' and outcome[key] else ''}")
    return outcome


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

METRICS = [("test_psnr", "PSNR (dB) ↑"), ("test_ssim", "SSIM ↑"), ("test_lpips", "LPIPS ↓"), ("test_fid", "FID ↓")]


def load_results(path: Path = SUMMARY_CSV) -> pd.DataFrame:
    """metrics_summary.csv with a `model_key` column; rows from before the scenario runner are dropped."""
    df = pd.read_csv(path)
    if "scenario" not in df.columns:
        return df.iloc[0:0]
    df = df[df["scenario"].notna()].copy()
    df["model_key"] = df["model"].map(MODEL_KEYS)
    return df


def main_results(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model: the main runs side by side."""
    rows = df[df["scenario"] == "main"].copy()
    rows["method"] = rows["model_key"].map(MODEL_LABELS)
    order = {key: i for i, key in enumerate(MODELS)}
    rows = rows.sort_values("model_key", key=lambda s: s.map(order))
    columns = ["method", "experiment_name", "best_epoch", "total_params", "train_time_min", "test_time_sec"]
    return rows[columns + [m for m, _ in METRICS]].reset_index(drop=True)


def scenario_results(df: pd.DataFrame, scenario_key: str, model: Optional[str] = None) -> pd.DataFrame:
    """Rows of one scenario, including each model's main run (the default value). `model` keeps one model."""
    scenario = SCENARIOS[scenario_key]
    rows = df[df["scenario"].isin(["main", scenario_key])]
    rows = rows[rows["model_key"].map(lambda m: isinstance(m, str) and scenario.applies_to(m))].copy()
    if model is not None:
        rows = rows[rows["model_key"] == model]
    rows["value"] = rows[scenario.field]
    rows = rows[rows["value"].notna()]
    order = {format_value(v): i for i, v in enumerate(scenario.values)}
    rows = rows[rows["value"].map(lambda v: format_value(_as_type(v, scenario)) in order)]
    rows["value_order"] = rows["value"].map(lambda v: order[format_value(_as_type(v, scenario))])
    rows["method"] = rows["model_key"].map(MODEL_LABELS)
    rows = rows.sort_values(["model_key", "value_order"])
    return rows[["method", "value", "experiment_name"] + [m for m, _ in METRICS] + ["train_time_min", "test_time_sec"]].reset_index(drop=True)


def _as_type(value: Any, scenario: Scenario) -> Any:
    """CSV values come back as float; convert them to the type used in the scenario definition."""
    sample = scenario.values[0]
    if isinstance(sample, str):
        return str(value)
    if isinstance(sample, int):
        return int(round(float(value)))
    return float(value)


def plot_scenario(df: pd.DataFrame, scenario_key: str, out_path: Optional[Path] = None, model: Optional[str] = None):
    """One panel per metric; x = scenario value, one line per model (or only `model`)."""
    import matplotlib.pyplot as plt

    scenario = SCENARIOS[scenario_key]
    table = scenario_results(df, scenario_key, model)
    if table.empty:
        return None

    labels = [format_value(v) for v in scenario.values]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 3.6))
    for method, rows in table.groupby("method", sort=False):
        x = [labels.index(format_value(_as_type(v, scenario))) for v in rows["value"]]
        for ax, (metric, _) in zip(axes, METRICS):
            ax.plot(x, rows[metric], marker="o", label=method)
    for ax, (_, title) in zip(axes, METRICS):
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlabel(scenario.field)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Scenario {scenario.number}: {scenario.title}")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return fig


def write_report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    df = load_results()
    if df.empty:
        print("No runs from the scenario runner in", SUMMARY_CSV)
        return
    print(main_results(df).to_string(index=False))
    for key, scenario in SCENARIOS.items():
        table = scenario_results(df, key)
        if table.empty:
            continue
        print(f"\nScenario {scenario.number}: {scenario.title}")
        print(table.to_string(index=False))
        out_path = PLOT_DIR / f"scenario{scenario.number}_{key}.png"
        plot_scenario(df, key, out_path)
        print("saved", out_path)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def select_plan(args: argparse.Namespace) -> Dict[str, List[str]]:
    if args.plan is not None:
        with open(args.plan, "r", encoding="utf-8") as f:
            plan = json.load(f)
    else:
        plan = copy.deepcopy(FULL_PLAN)
    unknown = set(plan) - {"main"} - set(SCENARIOS)
    if unknown:
        raise ValueError(f"Unknown scenarios in plan: {sorted(unknown)}")
    if args.scenarios:
        plan = {key: models for key, models in plan.items() if key in args.scenarios}
    if args.models:
        plan = {key: [m for m in models if m in args.models] for key, models in plan.items()}
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the proposal's experiments (main runs and Scenarios 1-6).")
    parser.add_argument("--plan", type=Path, help="JSON file {scenario: [models]}; default: every experiment of the proposal.")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), help="Only these models.")
    parser.add_argument("--scenarios", nargs="+", choices=["main"] + list(SCENARIOS), help="Only these scenarios.")
    parser.add_argument("--set", nargs="+", default=[], metavar="SECTION.KEY=VALUE", help="Override a setting in every run, e.g. data.num_workers=2.")
    parser.add_argument("--dry-run", action="store_true", help="List the runs and their status without running them.")
    parser.add_argument("--keep-last", action="store_true", help="Keep <run>_last.pt of finished scenario runs.")
    parser.add_argument("--report", action="store_true", help="Print scenario tables and save scenario plots.")
    args = parser.parse_args()

    if args.report:
        write_report()
        return

    runs = plan_runs(select_plan(args), parse_overrides(args.set))
    print_plan(runs)
    if args.dry_run:
        return
    outcome = execute(runs, keep_last=args.keep_last)
    if outcome["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
