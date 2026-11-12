"""Rerun every experiment of the paper, plus the JF17K second dataset, from a fresh clone (Windows or Linux).

    uv run --frozen python .harness/scripts/rerun_paper1.py setup    # data, pinned upstream code, text encoder; checks
    uv run --frozen python .harness/scripts/rerun_paper1.py run      # all runs, in order; rerun the same command to resume
    uv run --frozen python .harness/scripts/rerun_paper1.py judge    # verdicts on the rerun tree
    uv run --frozen python .harness/scripts/rerun_paper1.py report   # stored vs. rerun verdicts and means
    uv run --frozen python .harness/scripts/rerun_paper1.py all      # run, judge, report

Options for `run` and `all`: `--studies study1,study2,study3,hahe,jf17k` (default: all, in this order),
`--seeds 1 2 3 4 5`, `--device cuda`, `--step-sleep-ms 0`, `--dry-run` (print the commands, run nothing),
and `--root` (default `outputs/rerun`; Study 1 only accepts a root under `outputs/`).

Every command is the frozen one of its plan (README "Reproduce the runs"; docs/charter-second-dataset-v1.md §9
for JF17K). The one deliberate difference is the GPU idle after each optimiser step: the stored runs used
150 ms against hardware resets on the original machine. The idle does not change the computation, so the
default here is 0; pass `--step-sleep-ms 150` to match the stored runs exactly.

Runs go to `--root` with the same layout as the stored `outputs/`, so nothing stored is overwritten. A finished
run (its `summary.json` at the final epoch) is skipped and a partial one continues from its last checkpoint
(`--resume`), so after a crash or reboot the same command picks up where it stopped. A `LONG_RUN.lock` that is
older than the last boot was left by a reset and is handed over (`--steal-lock`); a newer one means another run
is alive, and the driver stops (exit 3). Standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "outputs" / "rerun"
STORED_ROOT = REPO / "outputs"
LOCK_PATH = REPO / ".harness" / "tmp" / "LONG_RUN.lock"
JUDGE = REPO / ".harness" / "scripts" / "judge_stare_input_representation.py"
STATS = REPO / ".harness" / "scripts" / "paper1_statistics.py"
EXIT_LOCKED = 3

STARE = "src.ontology.stare_bridge.runner"
HAHE = "src.ontology.hahe_bridge.runner"
ENCODER = "src.ontology.run_encoder_benchmark_v2"
SEEDS = (1, 2, 3, 4, 5)

# Study 1: one command per condition trains its arms on every seed (README "Study 1"). The arms are the ones in
# the stored run_config.json files: v2e trained `--arms hyper reified_binary_deep`, and v2c got its report-only
# flat_text line (quoted in the manuscript) from a second `--arms flat_text` command into the same folder.
STUDY1_TREE = "hnn_ontology_encoder_v2"
STUDY1_STATS_TREE = "hnn_ontology_paper1_stats"
STUDY1_FACTORS = ("v1_baseline", "v2a_inductive", "v2b_head", "v2c_text", "v2d_real", "v2_combined", "v2e_depth_parity")
STUDY1_ARMS = ("hyper", "reified_binary")  # src/ontology/baselines.py JUDGED_ARMS, the runner's default --arms
STUDY1_COMMANDS: tuple[tuple[str, tuple[str, ...] | None], ...] = (  # (condition, --arms or None for the default)
    ("v1_baseline", None), ("v2a_inductive", None), ("v2b_head", None), ("v2c_text", None),
    ("v2c_text", ("flat_text",)), ("v2d_real", None), ("v2_combined", None),
    ("v2e_depth_parity", ("hyper", "reified_binary_deep")),
)
PROBE = REPO / ".harness" / "scripts" / "probe_representation_split.py"  # Study 1 diagnostic behind Figure 4
PROBE_TREE = "hnn_ontology_representation_split"


@dataclasses.dataclass(frozen=True)
class GpuStudy:
    module: str
    arms: tuple[str, ...]
    epochs: int
    tree: str
    extra: tuple[str, ...] = ()


GPU_STUDIES: dict[str, GpuStudy] = {
    "study2": GpuStudy(STARE, ("hyper", "reified"), 401, "stare_input_representation_v1/judged"),
    "study3": GpuStudy(STARE, ("native_hyper", "native_reified", "native_prune"), 401, "stare_native_encoder_v1/judged"),
    "hahe": GpuStudy(HAHE, ("hahe",), 300, "hahe_same_harness_v1/judged"),
    "jf17k": GpuStudy(STARE, ("hyper", "reified", "native_hyper", "native_reified", "native_prune"), 401,
                      "second_dataset_v1/judged_jf17k", ("--dataset", "jf17k")),
}
STUDY_ORDER = ("study1", *GPU_STUDIES)

# name, study of the base arm, study of the compared arm, base, other, extra judge flags
COMPARISONS: tuple[tuple[str, str, str, str, str, tuple[str, ...]], ...] = (
    ("study2", "study2", "study2", "hyper", "reified", ()),
    ("study3_J1", "study3", "study3", "native_hyper", "native_reified", ()),
    ("study3_J2", "study3", "study3", "native_hyper", "native_prune", ()),
    ("hahe_J3", "study3", "hahe", "native_hyper", "hahe", ()),
    ("jf17k_K1", "jf17k", "jf17k", "hyper", "reified", ("--no-reproduction",)),
    ("jf17k_K2", "jf17k", "jf17k", "native_hyper", "native_reified", ("--no-reproduction",)),
    ("jf17k_K3", "jf17k", "jf17k", "native_hyper", "native_prune", ("--no-reproduction",)),
)

# JF17K, leakage-cleaned split inside the pinned StarE clone (charter-second-dataset-v1 §9; CRLF -> LF hashes)
JF17K_FILES = {
    "train.txt": "c9fc2a43fdca66f7bff8fec254c66d184bba03a5ee9492c4ceebfb45bac6493f",
    "test.txt": "2e5d590c8878b3f1dd36baffb1ccd00ed96d277d9d5d159ffc819865ef24c0bf",
}
JF17K_DIR = REPO / "third_party" / "StarE" / "data" / "clean" / "jf17k"
TEXT_ENCODER = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42")


@dataclasses.dataclass
class Run:
    study: str
    arm: str  # the condition name for Study 1
    seed: int | None  # None for Study 1 (one command covers every seed)
    out: Path
    argv: list[str]
    epochs: int = 0
    seeds: tuple[int, ...] = SEEDS
    arms: tuple[str, ...] = ()  # Study 1: the arms this command trains

    @property
    def label(self) -> str:
        extra = f" ({','.join(self.arms)})" if self.study == "study1" and self.arms else ""
        return f"{self.study} {self.arm}{extra}" + ("" if self.seed is None else f" seed {self.seed}")


def _num(value: float) -> str:
    return f"{value:g}"


def plan_runs(studies: Sequence[str], *, root: Path, python: str, seeds: Sequence[int] = SEEDS,
              step_sleep_ms: float = 0.0, device: str = "cuda") -> list[Run]:
    """The runs of `studies` in order; GPU studies go seed first (seed 1 of every arm, then seed 2, ...)."""
    root, seeds = Path(root), tuple(seeds)
    runs: list[Run] = []
    for study in studies:
        if study == "study1":
            tree = root / STUDY1_TREE
            for factor, arms in STUDY1_COMMANDS:
                argv = [python, "-m", ENCODER, "--factor", factor, "--seeds", *map(str, seeds),
                        "--out", str(tree), "--device", "auto"] + (["--arms", *arms] if arms else [])
                runs.append(Run(study, factor, None, tree / factor, argv, seeds=seeds, arms=arms or STUDY1_ARMS))
            probe_out = root / PROBE_TREE
            runs.append(Run(study, "figure4_probe", None, probe_out, [python, str(PROBE), "--out", str(probe_out)]))
            continue
        if study not in GPU_STUDIES:
            raise ValueError(f"unknown study {study!r}; choose from {', '.join(STUDY_ORDER)}")
        spec = GPU_STUDIES[study]
        for seed in seeds:
            for arm in spec.arms:
                out = root / spec.tree / arm / f"seed_{seed}"
                argv = [python, "-m", spec.module, "--arm", arm, "--seed", str(seed), "--epochs", str(spec.epochs),
                        "--eval-every", "10", "--chunk", "5", "--device", device, "--use-test", "--resume",
                        "--step-sleep-ms", _num(step_sleep_ms), "--out", str(out), *spec.extra]
                runs.append(Run(study, arm, seed, out, argv, epochs=spec.epochs, seeds=seeds))
    return runs


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_done(run: Run) -> bool:
    if run.study == "study1":
        if not run.arms:  # the Figure 4 diagnostic writes its summary last
            return (run.out / "summary.json").exists()
        # the condition's aggregate is rebuilt from these per-seed files (run_encoder_benchmark_v2.collect_rows)
        return (run.out / "judgment.json").exists() and all(
            (run.out / arm / f"seed_{seed}" / "summary.json").exists() for arm in run.arms for seed in run.seeds)
    summary = _read_json(run.out / "summary.json")
    return isinstance(summary, dict) and int(summary.get("epochs_done", 0) or 0) >= run.epochs


def boot_time() -> float | None:
    """Wall-clock time of the last boot, or None where it cannot be read."""
    try:
        if sys.platform.startswith("linux"):
            return time.time() - float(Path("/proc/uptime").read_text().split()[0])
        if sys.platform == "win32":
            import ctypes

            ticks = ctypes.windll.kernel32.GetTickCount64
            ticks.restype = ctypes.c_ulonglong
            return time.time() - ticks() / 1000.0
        if sys.platform == "darwin":
            text = subprocess.run(["sysctl", "-n", "kern.boottime"],  # noqa: S607 - system tool, fixed arguments
                                  capture_output=True, text=True, check=True).stdout
            return float(text.split("sec =")[1].split(",")[0])
    except (OSError, ValueError, IndexError, AttributeError, subprocess.SubprocessError):
        return None
    return None


def lock_action(lock_path: Path, boot_time: float | None) -> str:
    """'none' without a lock; 'steal' for a lock written before the last boot; otherwise 'refuse'."""
    if not lock_path.exists():
        return "none"
    if boot_time is None:
        return "refuse"
    return "steal" if lock_path.stat().st_mtime < boot_time else "refuse"


def _log(path: Path, text: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _quote(argv: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(argv)) if os.name == "nt" else shlex.join(argv)


def default_runner(argv: Sequence[str], log_dir: Path) -> int:
    """Run one command from the repository root, appending its output to stdout.log / stderr.log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with (log_dir / "stdout.log").open("ab") as out, (log_dir / "stderr.log").open("ab") as err:
        # argv is built by plan_runs from this file's constants, never from outside input
        return subprocess.run(list(argv), cwd=REPO, stdout=out, stderr=err, env=env, check=False).returncode  # noqa: S603


def execute(runs: Sequence[Run], *, runner: Callable[[Sequence[str], Path], int] = default_runner,
            lock_path: Path = LOCK_PATH, log_path: Path, dry_run: bool = False) -> int:
    """Run what is not finished, one at a time; stop at the first non-zero exit and return it."""
    for run in runs:
        if run_done(run):
            if dry_run:
                print(f"# done, skipped: {run.label}")
            else:
                _log(log_path, f"skip {run.label} (finished)")
            continue
        argv = list(run.argv)
        if dry_run:
            print(_quote(argv))
            continue
        action = lock_action(lock_path, boot_time())
        if action == "refuse":
            _log(log_path, f"stop: {lock_path} is held by a live run (or the boot time is unknown); "
                           "wait for it, or delete the lock if no run is alive")
            return EXIT_LOCKED
        if action == "steal" and run.study != "study1":
            argv.append("--steal-lock")
            _log(log_path, "lock left from before the last boot: handing it over (--steal-lock)")
        _log(log_path, f"start {run.label}: {_quote(argv)}")
        code = runner(argv, run.out)
        _log(log_path, f"end {run.label} exit {code}")
        if code != 0:
            _log(log_path, f"stop after a failure; see {run.out / 'stderr.log'}")
            return code
    return 0


@dataclasses.dataclass
class JudgeCommand:
    name: str
    argv: list[str]
    complete: bool
    started: bool


def _study_runs(study: str, root: Path, arm: str) -> list[Run]:
    return [r for r in plan_runs([study], root=root, python="") if r.arm == arm]


def judge_commands(root: Path, *, python: str) -> list[JudgeCommand]:
    """The judge call of every comparison; `--partial` (interim table, no verdict) until all its runs are done."""
    root = Path(root)
    commands: list[JudgeCommand] = []
    for name, base_study, other_study, base, other, extra in COMPARISONS:
        runs = _study_runs(base_study, root, base) + _study_runs(other_study, root, other)
        argv = [python, str(JUDGE), "--root", str(root / GPU_STUDIES[base_study].tree)]
        if (base, other) != ("hyper", "reified"):
            argv += ["--base", base, "--other", other]
        if other_study != base_study:
            spec = GPU_STUDIES[other_study]
            argv += ["--other-root", str(root / spec.tree), "--other-epochs", str(spec.epochs)]
        argv += list(extra)
        complete = all(run_done(r) for r in runs)
        if not complete:
            argv.append("--partial")
        started = any((r.out / "summary.json").exists() for r in runs)
        commands.append(JudgeCommand(name, argv, complete, started))
    study1 = plan_runs(["study1"], root=root, python="")
    commands.append(JudgeCommand(
        "study1_stats",
        [python, str(STATS), "--src", str(root / STUDY1_TREE), "--out", str(root / STUDY1_STATS_TREE)],
        all(run_done(r) for r in study1), any((r.out / "summary.json").exists() for r in study1)))
    return commands


def _judgment_path(root: Path, base_study: str, other_study: str, base: str, other: str) -> Path:
    tree = root / GPU_STUDIES[other_study if other_study != base_study else base_study].tree
    name = "judgment.json" if (base, other) == ("hyper", "reified") else f"judgment_{other}_vs_{base}.json"
    return tree / name


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def comparisons(root: Path) -> dict[str, dict[str, Any] | None]:
    """Verdict and per-arm means of every comparison found under `root` (None where there is none)."""
    root = Path(root)
    table: dict[str, dict[str, Any] | None] = {}
    for name, base_study, other_study, base, other, _ in COMPARISONS:
        data = _read_json(_judgment_path(root, base_study, other_study, base, other))
        if not isinstance(data, dict):
            table[name] = None
            continue
        rows = data.get("rows") or []
        means = {arm: {label: _mean([r[arm][key] for r in rows if r.get(arm)])
                       for label, key in (("mrr", "mrr"), ("hits@10", "hits_at 10"))} for arm in (base, other)}
        table[name] = {"verdict": data.get("verdict", "partial"), "means": means}
    for factor in STUDY1_FACTORS:
        judgment = _read_json(root / STUDY1_TREE / factor / "judgment.json")
        rows = _read_json(root / STUDY1_TREE / factor / "summary.json")
        if not isinstance(judgment, dict) or not isinstance(rows, list):
            table[f"study1_{factor}"] = None
            continue
        metrics = judgment.get("metrics") or ["retrieval.recall@5", "completion.acc@1"]  # the condition's judged pair
        judged = [a for a in (judgment.get("proposal"), judgment.get("control")) if a]
        arms = judged + sorted({r.get("arm") for r in rows if isinstance(r, dict)} - set(judged))
        means = {arm: {m: _mean([_dotted(r, m) for r in rows if r.get("arm") == arm and _dotted(r, m) is not None])
                       for m in metrics} for arm in arms}
        table[f"study1_{factor}"] = {"verdict": judgment.get("verdict", "partial"), "means": means}
    return table


def _dotted(row: dict[str, Any], path: str) -> float | None:
    value: Any = row
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value if isinstance(value, (int, float)) else None


def _means_text(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "—"
    parts = []
    for arm, metrics in entry["means"].items():
        values = " / ".join(f"{k} {v:.4f}" for k, v in metrics.items() if v is not None)
        parts.append(f"{arm} {values}" if values else f"{arm} —")
    return "; ".join(parts)


def report(stored_root: Path, rerun_root: Path) -> str:
    stored, rerun = comparisons(stored_root), comparisons(rerun_root)
    lines = ["| comparison | stored verdict | rerun verdict | stored means (seeds 1–5) | rerun means |",
             "|---|---|---|---|---|"]
    for name in stored:
        s, r = stored[name], rerun.get(name)
        lines.append(f"| {name} | {s['verdict'] if s else '—'} | {r['verdict'] if r else '—'} | "
                     f"{_means_text(s)} | {_means_text(r)} |")
    return "\n".join(lines)


# ---- sub-commands ----

def _call(argv: Sequence[str]) -> int:
    print(f"$ {_quote(argv)}", flush=True)
    return subprocess.run(list(argv), cwd=REPO, check=False).returncode  # noqa: S603 - argv built from constants here


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cmd_setup(python: str) -> int:
    name, revision = TEXT_ENCODER
    steps = [
        [python, "-c", "from src.ontology.real_data import fetch_wd50k; fetch_wd50k()"],  # before StarE: its check uses it
        [python, str(REPO / ".harness" / "scripts" / "fetch_stare.py")],
        [python, str(REPO / ".harness" / "scripts" / "fetch_hahe.py")],
        [python, "-c", f"from huggingface_hub import snapshot_download; snapshot_download({name!r}, revision={revision!r})"],
    ]
    for argv in steps:
        code = _call(argv)
        if code != 0:
            print(f"setup failed at: {_quote(argv)}", file=sys.stderr)
            return code
    bad = [f for f, digest in JF17K_FILES.items()
           if not (JF17K_DIR / f).exists() or _sha256_lf(JF17K_DIR / f) != digest]
    if bad:
        print(f"JF17K files missing or changed in {JF17K_DIR}: {bad}", file=sys.stderr)
        return 1
    print(f"JF17K (cleaned) verified: {', '.join(JF17K_FILES)}")
    return _call([python, "-c", "import torch; ok = torch.cuda.is_available(); "
                  "print('torch', torch.__version__, '| CUDA', ok, '|', "
                  "torch.cuda.get_device_name(0) if ok else 'no GPU: the StarE and HAHE runs need one')"])


def cmd_judge(root: Path, python: str) -> int:
    worst = 0
    for command in judge_commands(root, python=python):
        if not command.started:
            print(f"# {command.name}: no runs yet, skipped")
            continue
        if command.name == "study1_stats" and not command.complete:
            print("# study1_stats: Study 1 is not finished, skipped")
            continue
        worst = max(worst, _call(command.argv))
    return worst


def cmd_report(root: Path) -> int:
    text = report(STORED_ROOT, root)
    path = Path(root) / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Stored vs. rerun\n\n" + text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwritten to {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("setup", "run", "judge", "report", "all"))
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="where the rerun goes (default: outputs/rerun)")
    parser.add_argument("--studies", default=",".join(STUDY_ORDER), help="comma-separated, run in this order")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="cuda", help="StarE and HAHE runs (Study 1 always uses --device auto)")
    parser.add_argument("--step-sleep-ms", type=float, default=0.0, help="GPU idle after each step; stored runs: 150")
    parser.add_argument("--dry-run", action="store_true", help="print the commands of `run`, execute nothing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a cp949 / cp1252 console must not stop the driver over a dash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    root, python = Path(args.root).resolve(), sys.executable
    if args.command == "setup":
        return cmd_setup(python)
    if args.command in ("run", "all"):
        studies = [s.strip() for s in args.studies.split(",") if s.strip()]
        runs = plan_runs(studies, root=root, python=python, seeds=args.seeds,
                         step_sleep_ms=args.step_sleep_ms, device=args.device)
        code = execute(runs, log_path=root / "driver.log", dry_run=args.dry_run)
        if code != 0 or args.dry_run or args.command == "run":
            return code
    if args.command in ("judge", "all"):
        code = cmd_judge(root, python)
        if code != 0 or args.command == "judge":
            return code
    return cmd_report(root)


if __name__ == "__main__":
    sys.exit(main())
