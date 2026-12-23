# Preserve, Do Not Reify

Code, run artifacts, plans and checks for the manuscript
**"Same Model, Different Graph: Keeping N-ary Facts Whole versus Reifying Them in Knowledge Graph Completion"**
([`papers/preserve_vs_reify/preserve_vs_reify.pdf`](papers/preserve_vs_reify/preserve_vs_reify.pdf)).

The paper holds a link-prediction model fixed and changes only how an n-ary fact enters it: whole (a hyperedge,
or StarE's qualifier-carrying edge) or as its standard reification (a statement node joined to each participant
by a binary edge). Every judged comparison is decided by one rule written down before its results were seen:
an arm wins a seed if it is strictly better on it, and wins the comparison only if it wins **both** judged
metrics on at least 4 of 5 seeds. Section 4.4 of the manuscript states how far the timing of each plan can be
verified.

## Results at a glance

Every number below comes from one from-scratch rerun of all experiments on an RTX 5070, stored in
`results/paper1_rtx5070/`. So does every run result in the manuscript (revision 5, 2026-11-28; see
[Two sets of runs](#two-sets-of-runs)).

| Study | Comparison | Result (mean of seeds 1–5) | Seeds won |
|---|---|---|---|
| 1 | One role-aware hypergraph encoder, hyperedge (`preserve`) vs. reified graph, seven conditions (synthetic world and WD50K(100)) | `preserve` ahead in every condition, e.g. baseline recall@5 / acc@1 0.863 / 0.502 vs. 0.677 / 0.442 | 5/5 on both metrics in the six judged conditions; the condition pre-specified as report-only (A+B+C) 5/5 and 4/5 |
| 2 | Unmodified StarE code, native graph vs. reified graph, WD50K(100), StarE protocol, 401 epochs | test MRR 0.6541 vs. 0.6468; Hits@10 0.7768 vs. 0.7711 | 5/5, 5/5 |
| 3 | Our encoder inside the StarE pipeline: `preserve` vs. `reify` vs. `prune` (qualifiers removed from the encoder) | test MRR 0.6632 vs. 0.6555 vs. 0.6522 | 5/5 against each control |
| 2 and 3 on JF17K | The same arms on JF17K (cleaned split; 31.0% of statements carry qualifiers) | StarE: native 0.3800 vs. reified 0.3785, no consistent order; our encoder: `preserve` 0.3787 vs. `reify` 0.3765 vs. `prune` 0.3745 (test MRR) | StarE: native ahead on MRR 3/5, Hits@10 5/5; ours: 4/5 and 5/5 against `reify`, 5/5 and 5/5 against `prune` |
| Position | HAHE's public code on the identical pipeline vs. our encoder (`preserve`) | test MRR 0.6772 vs. 0.6632; Hits@10 0.7939 vs. 0.7781 | HAHE 5/5 |

The last row compares models, not representations: our encoder is a vehicle for a controlled comparison, not a
competitive model.

The JF17K row repeats Studies 2 and 3 on a second dataset under a plan fixed before the runs
(`docs/charter-second-dataset-v1.md` §9): the same five StarE-pipeline arms and the same rule. Its runs and
judgments are in `results/paper1_rtx5070/second_dataset_v1/`, and `results/paper1_rtx5070/report.md` lists the
verdicts. §9 also fixed that the claim would extend to two datasets only if all three JF17K comparisons repeated
the WD50K(100) direction. StarE's comparison has no consistent order, so the manuscript (revision 5) reports the
result as it is and confines its claim on real data to WD50K(100). The run departs from §9 in four ways, recorded
after it finished:
- it ran on the second machine;
- the GPU idle after each step was 0 ms instead of 150 ms;
- the eight JF17K runs the first machine had finished are not used;
- the commands came from `rerun_paper1.py`, not from `run_stare_judged.ps1`.

§10 of the plan records that, on the first machine, test metrics of one arm and one seed of that earlier, stopped
JF17K run were seen before any judgment. The plan was not changed afterwards.

**Correction, 2026-12-23.** Until this date the manuscript, `docs/hnn-ontology-encoder-v2-results.md` and
`docs/hnn-ontology-paper1-draft-en.md` said that Study 1 used filtered ranking, and the manuscript said that it ranked
all entities. The code (`completion_metrics` in `src/ontology/evaluate.py`) does not remove other correct answers, and
on the synthetic world the candidates are the entities of the masked role's type. For WD50K(100) this departs from the
plan (`docs/charter-hnn-ontology-encoder-v2.md`, V2-D), which specified filtered ranking. Both arms are ranked in the
same way; no number or verdict changed, and no filtered values were computed. Studies 2 and 3 use StarE's filtered
ranking, as stated.

## Repository layout

Paths are the ones of the research repository the runs came from, so every script runs unchanged.

| Path | Contents |
|---|---|
| `src/ontology/` | Study 1 encoder, synthetic world, WD50K loader, training and evaluation (`run_encoder_benchmark_v2.py`) |
| `src/ontology/stare_bridge/` | Studies 2–3: runs the pinned StarE code, the reified graph and our encoder inside StarE's pipeline |
| `src/ontology/hahe_bridge/` | HAHE comparison: feeds HAHE's unmodified code the rows, queries, candidates and scoring of Studies 2–3 |
| `third_party/*.lock.json` | Pinned commits and file hashes of StarE and HAHE (their code is fetched, not redistributed) |
| `.harness/scripts/` | Fetching, the run drivers, the judge, the claim and number checks, statistics, the PowerShell scripts that generate the manuscript's numbers, figures, manuscript build |
| `tests/` | Contract tests (82) for the encoder, the StarE and HAHE bridges, the judge and the rerun driver |
| `results/paper1_rtx5070/` | The runs the manuscript reports, all rerun on an RTX 5070: per-epoch metrics, per-run summaries and configurations, judgment files, statistics, the driver's log and `report.md`; same layout as `outputs/` |
| `outputs/` | The first runs on an RTX 3060 Ti (same kinds of artifacts), including the Study 2 pilot, which the manuscript no longer reports; the manuscript's figures (`hnn_ontology_figures_rtx5070/`) and the first runs' figures (`hnn_ontology_figures/`) |
| `docs/` | Plans ("charters") and result reports for each study, in Korean; `paper1-rtx5070-results.md` (English) holds every run number of the manuscript, generated from `results/paper1_rtx5070/` |
| `papers/preserve_vs_reify/` | Manuscript source, bibliography and built PDF |

Not included: model checkpoints and per-run logs, the StarE and HAHE code (fetched at pinned commits), WD50K(100)
(downloaded from the StarE release).

## Two sets of runs

The runs were first made on an RTX 3060 Ti (8 GB) and are stored in `outputs/`. Every experiment was then rerun
from a fresh clone of this repository on an RTX 5070 (12 GB, driver 610.88) by `.harness/scripts/rerun_paper1.py`,
from 2026-11-13 to 2026-11-24 (branch `rerun-results`, commit 12fe14c). That rerun is copied unchanged to
`results/paper1_rtx5070/`, and the manuscript reports only it (revision 4, 2026-11-27; JF17K added in revision 5,
2026-11-28).

- All 11 verdicts are the same on both GPUs: the seven Study 1 conditions (counting the report-only one), Study 2, the two Study 3 comparisons
  and the HAHE comparison.
- Means differ slightly. In Studies 2 and 3 and the HAHE comparison, mean test MRR moved by at most 0.002 per arm.
  In Study 1's synthetic conditions, the reified controls (`reified_binary`, and `reified_binary_deep` in the depth
  condition) amplify last-bit floating-point differences between the GPUs, while `hyper` does not; in the real-data
  condition D, both arms changed only beyond the fourth decimal. As a result, the report-only A+B+C condition won completion on 4 of 5 seeds instead of 5, and
  10 of the 14 seed-paired tests are significant after Holm correction instead of 14. On one GPU, a Study 1 run
  repeats bit-identically.
- Not rerun: Study 2's 76-epoch pilot (`outputs/stare_input_representation_v1/{hyper,reified}/seed_0`) and a
  language-model attempt. Revision 4 reported them as first-machine runs; revision 5 removed both.
- JF17K has no first-run verdict: the first machine's run was stopped after 8 of its 25 runs.
- The result reports in `docs/` (Korean) were written from the first runs. The manuscript's numbers are in
  `docs/paper1-rtx5070-results.md`, which `.harness/scripts/paper1_results_doc.ps1` writes from
  `results/paper1_rtx5070/`. Its last section lists the first-run values that must not appear in the manuscript.

## Environment

Python 3.13 and [uv](https://docs.astral.sh/uv/). The lock pins every package; on Windows it installs the
PyTorch 2.10 CUDA 13.0 wheel, elsewhere PyTorch 2.10 from PyPI.

```bash
uv sync --frozen
```

Always run with `uv run --frozen` so the environment stays exactly the locked one.

`uv.lock` holds 89 packages for every platform, but a sync installs only the ones for yours. The installed count
includes the project itself and the `dev` group (pytest, hypothesis, Ruff):

| Platform | Packages installed |
|---|---|
| Windows | 70 (measured) |
| Linux x86-64 | 87, read from the lock's platform markers: PyTorch from PyPI adds 17 CUDA runtime packages and Triton |
| macOS | 69, read from the lock's platform markers |

To confirm the environment matches the lock, run `uv sync --frozen --dry-run`; it should say "Would make no
changes".

Fetch the data and the pinned upstream code (network access needed once). WD50K(100) must come first, because
the StarE check compares StarE's copy with it:

```bash
uv run --frozen python -c "from src.ontology.real_data import fetch_wd50k; fetch_wd50k()"
uv run --frozen python .harness/scripts/fetch_stare.py
uv run --frozen python .harness/scripts/fetch_hahe.py
```

## Check the paper without training (a few minutes)

```bash
uv run --frozen pytest -q

# Studies 2 and 3 and the HAHE comparison: recompute each verdict from the stored per-run summaries
uv run --frozen python .harness/scripts/judge_stare_input_representation.py --root results/paper1_rtx5070/stare_input_representation_v1/judged
uv run --frozen python .harness/scripts/judge_stare_input_representation.py --root results/paper1_rtx5070/stare_native_encoder_v1/judged --base native_hyper --other native_reified
uv run --frozen python .harness/scripts/judge_stare_input_representation.py --root results/paper1_rtx5070/stare_native_encoder_v1/judged --base native_hyper --other native_prune
uv run --frozen python .harness/scripts/judge_stare_input_representation.py --root results/paper1_rtx5070/stare_native_encoder_v1/judged --base native_hyper --other hahe --other-root results/paper1_rtx5070/hahe_same_harness_v1/judged --other-epochs 300

# Study 1: every headline number against its artifacts, and the seed-paired tests
uv run --frozen python .harness/scripts/verify_paper1_claims.py
uv run --frozen python .harness/scripts/paper1_statistics.py --src results/paper1_rtx5070/hnn_ontology_encoder_v2 --out results/paper1_rtx5070/hnn_ontology_paper1_stats

# the manuscript's source document, written again from the artifacts (PowerShell 7; run on Windows only so far)
pwsh .harness/scripts/paper1_results_doc.ps1

# every decimal number in the manuscript must appear in a source document, and none from the first runs
uv run --frozen python .harness/scripts/check_paper1_manuscript_numbers.py
```

The judge, the statistics script and the document script rewrite their output files, so `git diff` afterwards
shows whether anything changed. The judgment files store the folder they were judged in, so their `root` field
(and `other_root` in the HAHE judgment) changes. The same judge commands with `outputs/...` instead of `results/paper1_rtx5070/...` recompute the first
runs' verdicts.

### What we got for the manuscript's runs (2026-11-28, Windows 11)

| Check | Result |
|---|---|
| `results/paper1_rtx5070/` vs. `outputs/rerun/` of branch `rerun-results` at commit 12fe14c | 364 of 364 files identical up to line endings |
| Copied files vs. the research repository | Identical up to line endings, except the differences listed [below](#differences-from-the-research-repository) |
| `uv sync --frozen --dry-run` | "Would make no changes" (70 packages) |
| `pytest -q` | 82 passed, none skipped |
| Verdicts | Study 2 `hyper_wins` (StarE port 0.6541 vs. published 0.654); Study 3 `native_hyper_wins` twice; HAHE comparison `hahe_wins`; JF17K `no_consistent_order`, then `native_hyper_wins` twice |
| Recomputed files | Every judgment and summary file identical except the `root` (and `other_root`) path; the statistics files identical |
| `verify_paper1_claims.py` | 44 claims across 7 conditions match |
| `paper1_statistics.py` | 10/14 pairs significant after Holm correction, as in the paper |
| `paper1_results_doc.ps1` | Writes `docs/paper1-rtx5070-results.md` identical to the stored copy (98 generated lines, 202 first-run values listed) |
| `check_paper1_manuscript_numbers.py` | 353 of 353 decimal numbers found in the sources, none of them a first-run value |

### What we got on the first runs (2026-11-03, Windows 11, RTX 3060 Ti 8 GB)

These checks ran on `outputs/` with the scripts of that date, when the manuscript still reported the first runs.

| Check | Result |
|---|---|
| Copied files vs. the research repository | 366 of 366 identical (before the line-ending fix below) |
| `uv sync --frozen` | Installed 70 packages (the lock holds 89 for all platforms), every version the same as in the research environment |
| Fetch checks | StarE `b294b9e2` and HAHE `e35e0a7b` verified |
| `pytest -q` | 65 passed, none skipped |
| Verdicts | Study 2 `hyper_wins` (StarE port 0.6553 vs. published 0.654); Study 3 `native_hyper_wins` twice; HAHE comparison `hahe_wins` |
| Recomputed files | J1, J2, J3 and the statistics files byte-identical; Study 2's `judgment.json` differs only in its `root` path and an `arms` field that the current judge adds |
| `verify_paper1_claims.py` | 44 claims across 7 conditions match |
| `paper1_statistics.py` | 14/14 pairs significant after Holm correction, as the paper then reported |
| `check_paper1_manuscript_numbers.py` | 262 of 262 decimal numbers found in the sources |
| Study 1 retrained (baseline, seed 1, both arms) | Loss history and all 42 summary values bit-identical to the stored run; only wall-clock fields differ (about 4 minutes) |

## Rerun everything on another machine

One driver, `.harness/scripts/rerun_paper1.py`, runs every experiment of the paper and the JF17K second dataset
one after another (Windows or Linux, one GPU). It writes to `outputs/rerun/` with the same layout as the stored
`outputs/`, so nothing stored is overwritten and the two can be compared at the end.

Every command is the frozen one from [Reproduce the runs](#reproduce-the-runs). One setting differs: the stored
StarE and HAHE runs idled the GPU for 150 ms after each optimiser step, against hardware resets on our machine.
The idle does not change the computation, so the driver defaults to no idle. Pass `--step-sleep-ms 150` to match
the first runs' setting; the RTX 5070 rerun used the default.

| Study | Runs | Training time per run on our RTX 3060 Ti, idle removed | Peak GPU memory |
|---|---|---|---|
| 1 | 7 conditions, each 2 arms × 5 seeds; the `flat_text` line of condition C; the Figure 4 diagnostic (3 arms × 3 seeds) | about 4 minutes for one seed of both arms (baseline) | — |
| 2 | 2 arms × 5 seeds, 401 epochs | 5.3 h (`hyper`), 4.0 h (`reified`) | 1.5 GiB |
| 3 | 3 arms × 5 seeds, 401 epochs | 3.6–4.8 h | 2.8 GiB |
| HAHE | 5 seeds, 300 epochs | 9.5 h | 3.9 GiB |
| JF17K | 5 arms × 5 seeds, 401 epochs | 4.2–8.2 h (measured on seed 1) | 4.6 GiB |

That is about 300 GPU-hours of training on that card, plus a test evaluation every 10 epochs. A GPU with 6 GB is
enough. Each StarE and HAHE run keeps a checkpoint of about 90 MB, about 5 GB for all 55 runs.

Before a run that takes days: turn off sleep, and pause operating-system updates. A forced restart stops the run.
Running the same command again resumes it, but someone has to start that command.

```bash
git clone https://github.com/booobing/preserve-do-not-reify.git
cd preserve-do-not-reify
uv sync --frozen
uv run --frozen python .harness/scripts/rerun_paper1.py setup
uv run --frozen pytest -q
uv run --frozen python .harness/scripts/rerun_paper1.py run --dry-run
```

`setup` downloads WD50K(100), the pinned StarE and HAHE code and the frozen text encoder of condition C. It then
checks the JF17K files inside the StarE clone against the hashes in the plan and prints whether PyTorch sees the
GPU. `run --dry-run` prints every command without running anything.

Start the whole chain so that it keeps going after the terminal closes. `all` means run, then judge, then report.

```bash
# Linux
nohup uv run --frozen python .harness/scripts/rerun_paper1.py all >> outputs/rerun_console.log 2>&1 &
```

```powershell
# Windows: a minimised window that stays open while the chain runs
Start-Process -WindowStyle Minimized uv -ArgumentList 'run','--frozen','python','.harness/scripts/rerun_paper1.py','all'
```

- **Progress:** `outputs/rerun/driver.log` records one line per run start and end. Each run's own output is
  appended to `stdout.log` and `stderr.log` in its folder.
- **After a crash or reboot:** start the same command again. Finished runs are skipped and a partial run
  continues from its last checkpoint (every 5 epochs). A `.harness/tmp/LONG_RUN.lock` older than the last boot is
  handed over; a newer one means a run is still alive, and the driver stops with exit code 3.
- **Fewer runs:** `--studies jf17k`, `--studies study2,study3` or `--seeds 1 2` limit what runs.
  `--studies` also sets the order.

At any point, and once more at the end:

```bash
uv run --frozen python .harness/scripts/rerun_paper1.py judge
uv run --frozen python .harness/scripts/rerun_paper1.py report
```

- **`judge`** writes each StarE-pipeline verdict next to its rerun runs. While a comparison still has unfinished
  runs, it writes an interim table without a verdict (`--partial`). Once Study 1 is complete, it also writes the
  Study 1 statistics to `outputs/rerun/hnn_ontology_paper1_stats/`.
- **`report`** writes `outputs/rerun/report.md`. For the seven Study 1 conditions and the seven StarE-pipeline
  comparisons, it shows the stored and the rerun verdict and the per-arm means. JF17K has no stored result.
- **Exact numbers:** Study 1 repeats bit-identically on the same GPU model. Other hardware shifts the numbers:
  on the RTX 5070, Study 1's reified controls moved enough to change four seed-paired tests (see
  [Two sets of runs](#two-sets-of-runs)), while every verdict held. The comparison is by verdict and means for
  that reason.

Checkpoints and logs are ignored by git. The per-epoch metrics, summaries, run configurations, judgments and the
report are not, so committing `outputs/rerun/` on a branch brings the results back.

## Reproduce the runs

### Study 1

Runs in PyTorch's deterministic mode (the code sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`). Condition C uses a frozen
sentence encoder at a pinned revision and runs offline; download it once:

```bash
uv run --frozen python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42')"
```

```bash
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v1_baseline      --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2a_inductive    --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2b_head         --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2c_text         --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2c_text         --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto --arms flat_text
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2d_real         --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2_combined      --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto
uv run --frozen python -m src.ontology.run_encoder_benchmark_v2 --factor v2e_depth_parity --seeds 1 2 3 4 5 --out outputs/hnn_ontology_encoder_v2 --device auto --arms hyper reified_binary_deep
```

Running these into `outputs/hnn_ontology_encoder_v2` overwrites the stored artifacts; use another `--out` to
compare. Factor names map to the paper as: baseline, A inductive, B head parity, C frozen text, D real data,
A+B+C (report-only), depth + parity.

Two commands carry `--arms`, as the stored `run_config.json` files show (corrected 2026-11-12; earlier versions of
this README left them out):
- The depth condition trains its own control, `reified_binary_deep`. Without `--arms` the runner trains
  `reified_binary`, and the judgment then has no control arm to compare against.
- The structure-free `flat_text` line of condition C is report-only and quoted in the manuscript (recall@5 0.897).
  It comes from a second command into the same folder, because the aggregate is rebuilt from every seed's summary
  on disk.

### Studies 2 and 3 and the HAHE comparison

Each run trains on train + validation statements and is scored on the full WD50K(100) test set (10,594 queries).
One run took 9–14 hours on our RTX 3060 Ti with the idle below. Runs checkpoint every five epochs and resume with `--resume`. The
150 ms GPU idle after each optimiser step was added to stop hardware resets on our machine; it does not change
the computation.

Any OS, one run at a time (`<arm>`, `<k>` and `<study>` as below):

```bash
uv run --frozen python -m src.ontology.stare_bridge.runner --arm <arm> --seed <k> --epochs 401 --eval-every 10 --chunk 5 --device cuda --use-test --resume --step-sleep-ms 150 --out outputs/<study>/judged/<arm>/seed_<k>
uv run --frozen python -m src.ontology.hahe_bridge.runner  --arm hahe  --seed <k> --epochs 300 --eval-every 10 --chunk 5 --device cuda --use-test --resume --step-sleep-ms 150 --out outputs/hahe_same_harness_v1/judged/hahe/seed_<k>
```

| Study | `<study>` | Arms | Epochs |
|---|---|---|---|
| 2 | `stare_input_representation_v1` | `hyper` (StarE's native graph), `reified` | 401 |
| 3 | `stare_native_encoder_v1` | `native_hyper` (`preserve`), `native_reified` (`reify`), `native_prune` (`prune`) | 401 |
| HAHE | `hahe_same_harness_v1` | `hahe` | 300 |
| JF17K | `second_dataset_v1` (`judged_jf17k` instead of `judged`), add `--dataset jf17k` | `hyper`, `reified`, `native_hyper`, `native_reified`, `native_prune` | 401 |

On Windows, the driver runs all seeds of a study in sequence, skips finished runs and resumes partial ones after
a reset:

```powershell
powershell -File .harness/scripts/run_stare_judged.ps1 -Detach
powershell -File .harness/scripts/run_stare_judged.ps1 -Detach -Arms native_hyper,native_reified,native_prune -OutRoot outputs\stare_native_encoder_v1\judged
powershell -File .harness/scripts/run_stare_judged.ps1 -Detach -Module src.ontology.hahe_bridge.runner -Arms hahe -Epochs 300 -OutRoot outputs\hahe_same_harness_v1\judged
powershell -File .harness/scripts/run_stare_judged.ps1 -Detach -Dataset jf17k -Arms hyper,reified,native_hyper,native_reified,native_prune -OutRoot outputs\second_dataset_v1\judged_jf17k
```

JF17K is judged with `--no-reproduction`, because no published number for the cleaned split could be confirmed
(plan §9):
`judge_stare_input_representation.py --root outputs/second_dataset_v1/judged_jf17k --no-reproduction`, then the same
with `--base native_hyper --other native_reified` and with `--base native_hyper --other native_prune`. For the
stored RTX 5070 runs, use `--root results/paper1_rtx5070/second_dataset_v1/judged_jf17k`.

The driver waits until the GPU power limit is at most 160 W (`-MaxPowerW`) and stops if the SM clock exceeds
1,450 MHz (`-MaxClockMHz`); these guards are for our machine and can be turned off with `-SkipGpuGuard`.

Study 2's 76-epoch pilot (one seed, validation set; first machine only, not in the manuscript since revision 5) is
stored in `outputs/stare_input_representation_v1/{hyper,reified}/seed_0`; its budget rule is in
`docs/charter-stare-input-representation-v1.md` §5-b.

### Figures and manuscript

The manuscript's figures are drawn from `results/paper1_rtx5070/` into `outputs/hnn_ontology_figures_rtx5070/`:

```bash
uv run --frozen python .harness/scripts/make_paper1_figures.py --root results/paper1_rtx5070 --out outputs/hnn_ontology_figures_rtx5070       # Figures 1, 2 and 4
uv run --frozen python .harness/scripts/make_paper1_curve_figure.py --root results/paper1_rtx5070 --out outputs/hnn_ontology_figures_rtx5070 --no-pilot-marker  # Figure 3 (learning curves)
```

Without `--root` and `--out`, both scripts redraw the first runs' figures from `outputs/` into
`outputs/hnn_ontology_figures/` (the curve figure then marks the pilot budget, as the first runs' figure did). Figure 4 reads the Study 1 diagnostic stored in
`results/paper1_rtx5070/hnn_ontology_representation_split/`. `probe_representation_split.py` trains it again
(3 arms × 3 seeds; it uses a GPU if one is available). Without `--out` it writes to `outputs/hnn_ontology_representation_split/`.

`.harness/scripts/build_paper1_manuscript.sh` expects a TinyTeX installation under `.harness/tools/`; with any
other TeX distribution run `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` on `papers/preserve_vs_reify/preserve_vs_reify.tex`.

## Plans and reports

Each study has a written plan (arms, metrics, budget, seeds, judging rule, predictions) and a report written from
the artifacts. They are in Korean.

| Study | Plan | Report |
|---|---|---|
| 1 | `docs/charter-hnn-ontology-program-v1.md` (baseline), `docs/charter-hnn-ontology-encoder-v2.md` (conditions A–D, combined), `docs/charter-hnn-ontology-encoder-v2e-depth-parity.md` (depth); contracts in `docs/hnn-ontology-contracts-v1.md`; tests in `docs/charter-hnn-ontology-paper1-finishing.md` §3 | `docs/hnn-ontology-encoder-v2-results.md`, `docs/hnn-ontology-paper1-draft-en.md` |
| 2 | `docs/charter-stare-input-representation-v1.md` | `docs/stare-input-representation-v1-results.md` |
| 3 | `docs/charter-stare-native-encoder-v1.md` | `docs/stare-native-encoder-v1-results.md` |
| HAHE | `docs/charter-hahe-same-harness-v1.md` | `docs/hahe-same-harness-v1-results.md` |
| JF17K | `docs/charter-second-dataset-v1.md` (§8 data counts, §9 plan, §10 an observation before judging) | `docs/paper1-rtx5070-results.md` (no separate report) |
| Literature | — | `docs/related-work-hkg-comparison.md` |

The plans were written in a separate research repository; this repository is a copy, so its own history starts
after the runs. The reports describe the first runs (RTX 3060 Ti); the manuscript's numbers come from
`docs/paper1-rtx5070-results.md`.

## Differences from the research repository

- Code, tests, scripts, documents and artifacts are identical copies (up to line endings), except as listed
  below. One fix was made while
  building this repository and then applied to the research repository as well: `sha256_of` in
  `src/ontology/stare_bridge/upstream.py` normalises CRLF to LF, and the two lock files carry the matching hashes.
  Before, the upstream check only passed on a Windows checkout with `core.autocrlf=true`. Data loading and
  training are untouched.
- Added here only (2026-11-12): `.harness/scripts/rerun_paper1.py` and its tests, the optional `--src` and
  `--out` of `.harness/scripts/paper1_statistics.py`, and the optional `--out` of
  `.harness/scripts/probe_representation_split.py`. Without these options both scripts read and write exactly
  what they did before. The JF17K changes (`--dataset` in the StarE runner, `--no-reproduction` in the judge,
  `-Dataset` in the Windows driver, two tests, the plan) are copies from the research repository.
- `results/paper1_rtx5070/` was first committed here (branch `rerun-results`) and copied to the research
  repository unchanged. The manuscript's figures in `outputs/hnn_ontology_figures_rtx5070/` are tracked here only.
- The research repository has since added options for later work that this paper does not use: a
  qualifier-value training arm in `src/ontology/stare_bridge/runner.py`, and `-Accum` (gradient accumulation) in
  `.harness/scripts/run_stare_judged.ps1`. They are not copied. `runner.py` here is the version the RTX 5070
  rerun used; the rerun driver does not call `run_stare_judged.ps1`.
- `docs/paper1-rtx5070-results.md` and the PowerShell scripts that write it refer to `docs/charter.md` and
  `docs/checkpoints.md` of the research repository, which are not copied.
- `pyproject.toml` keeps only the dependencies this paper uses. `uv.lock` was relocked with the original
  cutoffs, so every remaining package has the same version.

## License

MIT for the code in this repository (see `LICENSE`). StarE (Galkin et al., 2020) and HAHE (Luo et al., 2023)
are both MIT-licensed. They are fetched from their repositories at pinned commits and not redistributed here.
WD50K(100) is part of the StarE release.
