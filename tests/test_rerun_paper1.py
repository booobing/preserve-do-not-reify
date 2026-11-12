"""Contract tests for .harness/scripts/rerun_paper1.py, the from-scratch rerun driver.

Pure: toy summary/judgment files in a temp tree and a fake process runner; no torch, no GPU, no network.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = "PY"


def _mod():
    spec = importlib.util.spec_from_file_location("rerun_paper1", REPO / ".harness/scripts/rerun_paper1.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["rerun_paper1"] = module
    spec.loader.exec_module(module)
    return module


def _summary(path: Path, epochs_done: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps({"epochs_done": epochs_done}), encoding="utf-8")


def _plan(r, studies, root, **kw):
    kw.setdefault("seeds", (1, 2, 3, 4, 5))
    kw.setdefault("step_sleep_ms", 0)
    kw.setdefault("device", "cuda")
    return r.plan_runs(studies, root=root, python=PY, **kw)


# ---- the commands are the frozen ones (README "Reproduce the runs", charter-second-dataset-v1 §9) ----

def test_stare_command_matches_the_readme_except_for_the_step_idle(tmp_path):
    r = _mod()
    run = _plan(r, ["study2"], tmp_path, step_sleep_ms=150)[0]
    out = tmp_path / "stare_input_representation_v1" / "judged" / "hyper" / "seed_1"
    assert run.argv == [PY, "-m", "src.ontology.stare_bridge.runner", "--arm", "hyper", "--seed", "1", "--epochs", "401",
                        "--eval-every", "10", "--chunk", "5", "--device", "cuda", "--use-test", "--resume",
                        "--step-sleep-ms", "150", "--out", str(out)]
    assert _plan(r, ["study2"], tmp_path)[0].argv[run.argv.index("--step-sleep-ms") + 1] == "0", "default: no idle"


def test_hahe_runs_300_epochs_with_its_own_runner(tmp_path):
    r = _mod()
    runs = _plan(r, ["hahe"], tmp_path)
    assert [x.seed for x in runs] == [1, 2, 3, 4, 5] and {x.arm for x in runs} == {"hahe"}
    argv = runs[0].argv
    assert argv[:3] == [PY, "-m", "src.ontology.hahe_bridge.runner"]
    assert argv[argv.index("--epochs") + 1] == "300"
    assert runs[0].out == tmp_path / "hahe_same_harness_v1" / "judged" / "hahe" / "seed_1"


def test_jf17k_adds_the_dataset_and_its_own_tree(tmp_path):
    r = _mod()
    runs = _plan(r, ["jf17k"], tmp_path)
    assert len(runs) == 25
    assert runs[0].argv[-2:] == ["--dataset", "jf17k"]
    assert runs[0].out.parent.parent == tmp_path / "second_dataset_v1" / "judged_jf17k"


def test_gpu_studies_run_seed_first(tmp_path):
    r = _mod()
    runs = _plan(r, ["study3"], tmp_path)
    assert [(x.seed, x.arm) for x in runs[:4]] == [
        (1, "native_hyper"), (1, "native_reified"), (1, "native_prune"), (2, "native_hyper")]


def test_study1_is_one_command_per_condition_plus_the_stored_extras(tmp_path):
    """The stored run_config.json files: v2e trained `--arms hyper reified_binary_deep`, and v2c got the
    report-only flat_text line (cited in the manuscript, 0.897) from a second `--arms flat_text` command."""
    r = _mod()
    runs = _plan(r, ["study1"], tmp_path)
    default = ("hyper", "reified_binary")
    assert [(x.arm, x.arms) for x in runs] == [
        ("v1_baseline", default), ("v2a_inductive", default), ("v2b_head", default), ("v2c_text", default),
        ("v2c_text", ("flat_text",)), ("v2d_real", default), ("v2_combined", default),
        ("v2e_depth_parity", ("hyper", "reified_binary_deep")), ("figure4_probe", ())]
    tree = str(tmp_path / "hnn_ontology_encoder_v2")
    assert runs[0].argv == [PY, "-m", "src.ontology.run_encoder_benchmark_v2", "--factor", "v1_baseline",
                            "--seeds", "1", "2", "3", "4", "5", "--out", tree, "--device", "auto"]
    assert runs[4].argv[-2:] == ["--arms", "flat_text"]
    assert runs[7].argv[-3:] == ["--arms", "hyper", "reified_binary_deep"]
    assert runs[8].argv == [PY, str(REPO / ".harness/scripts/probe_representation_split.py"),
                            "--out", str(tmp_path / "hnn_ontology_representation_split")]


def test_unknown_study_is_refused(tmp_path):
    r = _mod()
    with pytest.raises(ValueError):
        _plan(r, ["study9"], tmp_path)


def test_default_root_is_under_outputs_so_study1_accepts_it():
    r = _mod()
    assert r.DEFAULT_ROOT == REPO / "outputs" / "rerun"


# ---- skip finished, resume partial ----

def test_stare_run_is_done_only_at_its_final_epoch(tmp_path):
    r = _mod()
    run = _plan(r, ["study2"], tmp_path)[0]
    assert not r.run_done(run)
    _summary(run.out, 400)
    assert not r.run_done(run)
    _summary(run.out, 401)
    assert r.run_done(run)


def test_study1_condition_is_done_when_every_arm_seed_summary_is_on_disk(tmp_path):
    """The aggregate is rebuilt from the per-seed summaries (collect_rows), so those are what counts."""
    r = _mod()
    runs = _plan(r, ["study1"], tmp_path)
    run, flat, probe = runs[0], runs[4], runs[8]
    d = tmp_path / "hnn_ontology_encoder_v2" / "v1_baseline"
    for arm in ("hyper", "reified_binary"):
        for seed in (1, 2, 3, 4, 5):
            _summary(d / arm / f"seed_{seed}", 0)
    assert not r.run_done(run), "no judgment yet"
    (d / "judgment.json").write_text("{}", encoding="utf-8")
    assert r.run_done(run)
    (d / "reified_binary" / "seed_5" / "summary.json").unlink()
    assert not r.run_done(run)
    for seed in (1, 2, 3, 4, 5):
        _summary(tmp_path / "hnn_ontology_encoder_v2" / "v2c_text" / "flat_text" / f"seed_{seed}", 0)
    (tmp_path / "hnn_ontology_encoder_v2" / "v2c_text" / "judgment.json").write_text("{}", encoding="utf-8")
    assert r.run_done(flat)
    assert not r.run_done(probe)
    (tmp_path / "hnn_ontology_representation_split").mkdir()
    (tmp_path / "hnn_ontology_representation_split" / "summary.json").write_text("{}", encoding="utf-8")
    assert r.run_done(probe)


class FakeRunner:
    def __init__(self, codes=None):
        self.calls: list[list[str]] = []
        self.codes = list(codes or [])

    def __call__(self, argv, log_dir):
        self.calls.append(list(argv))
        return self.codes.pop(0) if self.codes else 0


def test_execute_skips_finished_runs_and_stops_at_the_first_failure(tmp_path):
    r = _mod()
    runs = _plan(r, ["study2"], tmp_path, seeds=(1, 2))
    _summary(runs[0].out, 401)
    fake = FakeRunner(codes=[0, 7])
    code = r.execute(runs, runner=fake, lock_path=tmp_path / "LONG_RUN.lock", log_path=tmp_path / "driver.log")
    assert code == 7
    assert [c[c.index("--arm") + 1] + c[c.index("--seed") + 1] for c in fake.calls] == ["reified1", "hyper2"]
    log = (tmp_path / "driver.log").read_text(encoding="utf-8")
    assert "skip" in log and "exit 7" in log


def test_dry_run_executes_nothing(tmp_path, capsys):
    r = _mod()
    runs = _plan(r, ["hahe"], tmp_path)
    fake = FakeRunner()
    assert r.execute(runs, runner=fake, lock_path=tmp_path / "LONG_RUN.lock", log_path=tmp_path / "driver.log",
                     dry_run=True) == 0
    assert fake.calls == [] and not (tmp_path / "driver.log").exists()
    assert capsys.readouterr().out.count("src.ontology.hahe_bridge.runner") == 5


# ---- a lock left by a reset is handed over, a live one is not ----

def test_lock_older_than_the_boot_is_stolen_a_newer_one_refuses(tmp_path):
    r = _mod()
    lock = tmp_path / "LONG_RUN.lock"
    assert r.lock_action(lock, boot_time=1000.0) == "none"
    lock.write_text("{}", encoding="utf-8")
    os.utime(lock, (500.0, 500.0))
    assert r.lock_action(lock, boot_time=1000.0) == "steal"
    os.utime(lock, (1500.0, 1500.0))
    assert r.lock_action(lock, boot_time=1000.0) == "refuse"
    assert r.lock_action(lock, boot_time=None) == "refuse", "unknown boot time: never guess"


def test_execute_passes_steal_lock_only_for_a_stale_lock(tmp_path, monkeypatch):
    r = _mod()
    runs = _plan(r, ["study2"], tmp_path, seeds=(1,))[:1]
    lock = tmp_path / "LONG_RUN.lock"
    lock.write_text("{}", encoding="utf-8")
    os.utime(lock, (500.0, 500.0))
    monkeypatch.setattr(r, "boot_time", lambda: 1000.0)
    fake = FakeRunner()
    assert r.execute(runs, runner=fake, lock_path=lock, log_path=tmp_path / "driver.log") == 0
    assert fake.calls[0][-1] == "--steal-lock"
    os.utime(lock, (1500.0, 1500.0))
    fake = FakeRunner()
    assert r.execute(runs, runner=fake, lock_path=lock, log_path=tmp_path / "driver.log") == r.EXIT_LOCKED
    assert fake.calls == []


# ---- judging and the stored-vs-rerun report ----

def test_judge_commands_cover_the_six_stare_verdicts_and_mark_unfinished_ones_partial(tmp_path):
    r = _mod()
    cmds = r.judge_commands(tmp_path, python=PY)
    names = [c.name for c in cmds]
    assert names == ["study2", "study3_J1", "study3_J2", "hahe_J3", "jf17k_K1", "jf17k_K2", "jf17k_K3", "study1_stats"]
    by = {c.name: c.argv for c in cmds}
    assert by["jf17k_K1"][-1] == "--partial" and "--no-reproduction" in by["jf17k_K1"]
    assert "--no-reproduction" not in by["study2"]
    j3 = by["hahe_J3"]
    assert j3[j3.index("--other-root") + 1] == str(tmp_path / "hahe_same_harness_v1" / "judged")
    assert j3[j3.index("--other-epochs") + 1] == "300"
    assert by["study1_stats"][-4:] == ["--src", str(tmp_path / "hnn_ontology_encoder_v2"),
                                       "--out", str(tmp_path / "hnn_ontology_paper1_stats")]
    for seed in (1, 2, 3, 4, 5):
        for arm in ("hyper", "reified"):
            _summary(tmp_path / "stare_input_representation_v1" / "judged" / arm / f"seed_{seed}", 401)
    assert "--partial" not in {c.name: c.argv for c in r.judge_commands(tmp_path, python=PY)}["study2"]


def _judgment(path: Path, base: str, other: str, verdict: str, base_mrr: float, other_mrr: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"seed": s, base: {"mrr": base_mrr, "hits_at 10": base_mrr + 0.1},
             other: {"mrr": other_mrr, "hits_at 10": other_mrr + 0.1}} for s in (1, 2, 3, 4, 5)]
    path.write_text(json.dumps({"verdict": verdict, "rows": rows}), encoding="utf-8")


def test_report_reads_verdicts_and_means_from_both_trees(tmp_path):
    r = _mod()
    stored, rerun = tmp_path / "stored", tmp_path / "rerun"
    _judgment(stored / "stare_input_representation_v1" / "judged" / "judgment.json", "hyper", "reified", "hyper_wins", 0.65, 0.64)
    _judgment(rerun / "stare_input_representation_v1" / "judged" / "judgment.json", "hyper", "reified", "no_consistent_order", 0.60, 0.61)
    d = stored / "hnn_ontology_encoder_v2" / "v2e_depth_parity"
    d.mkdir(parents=True)
    (d / "judgment.json").write_text(json.dumps({
        "verdict": "success", "metrics": ["retrieval.recall@5", "completion.mrr"],
        "proposal": "hyper", "control": "reified_binary_deep"}), encoding="utf-8")
    rows = [{"arm": a, "seed": s, "retrieval": {"recall@5": v}, "completion": {"mrr": v / 2}}
            for a, v in (("hyper", 0.8), ("reified_binary_deep", 0.6), ("flat_text", 0.9)) for s in (1, 2, 3, 4, 5)]
    (d / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    table = r.comparisons(stored)
    assert table["study2"]["verdict"] == "hyper_wins"
    assert table["study2"]["means"]["hyper"]["mrr"] == pytest.approx(0.65)
    means = table["study1_v2e_depth_parity"]["means"]
    assert means["hyper"]["retrieval.recall@5"] == pytest.approx(0.8), "the judged metrics of that condition"
    assert means["reified_binary_deep"]["completion.mrr"] == pytest.approx(0.3), "its own control arm"
    assert means["flat_text"]["retrieval.recall@5"] == pytest.approx(0.9), "report-only arms are shown too"
    assert table["jf17k_K1"] is None, "no stored JF17K result"
    text = r.report(stored, rerun)
    line = next(ln for ln in text.splitlines() if ln.startswith("| study2 "))
    assert "hyper_wins" in line and "no_consistent_order" in line and "0.6500" in line and "0.6000" in line
    assert "| jf17k_K1 | — | — |" in text
