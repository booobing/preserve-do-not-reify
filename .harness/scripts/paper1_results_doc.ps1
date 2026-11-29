param(
  [string]$NewRoot = "results/paper1_rtx5070",   # the runs the manuscript reports (RTX 5070 rerun)
  [string]$OldRoot = "outputs",                  # the first runs (RTX 3060 Ti), only for the superseded list
  [string]$Out = "docs/paper1-rtx5070-results.md"
)
# Writes docs/paper1-rtx5070-results.md, the single source document for every run result in the Paper 1
# manuscript (revision 4, docs/charter.md 2026-11-27; JF17K added in revision 5, 2026-11-28). PowerShell only and read-only on the run trees, so it can run
# while a GPU run holds LONG_RUN.lock. Run from the repository root:
#   pwsh .harness/scripts/paper1_results_doc.ps1
# The last section lists first-run values that no longer belong in the manuscript;
# check_paper1_manuscript_numbers.py fails if one of them appears in the text.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
# .NET file calls do not follow PowerShell's location, so hand the child scripts absolute paths.
# The document names the roots as given, so no local path ends up in it (it is copied to the public repository).
$NewRootShown = $NewRoot; $OldRootShown = $OldRoot
$NewRoot = (Resolve-Path $NewRoot).Path; $OldRoot = (Resolve-Path $OldRoot).Path
$tmp = New-Item -ItemType Directory -Force (Join-Path ([System.IO.Path]::GetTempPath()) "paper1_results_doc")
& "$here\paper1_numbers_extract.ps1" -Root $NewRoot > "$tmp\new.tsv"
& "$here\paper1_numbers_extract.ps1" -Root $OldRoot > "$tmp\old.tsv"
$newRows = & "$here\paper1_latex_rows.ps1" -Tsv "$tmp\new.tsv"
$oldRows = & "$here\paper1_latex_rows.ps1" -Tsv "$tmp\old.tsv"

$re = '(?<![\w.])[+-]?\d+\.\d+(?!\w|\.\d)'   # same pattern as check_paper1_manuscript_numbers.py
function Get-Nums($text) { @([regex]::Matches($text, $re) | ForEach-Object { $_.Value.TrimStart('+', '-') } | Sort-Object -Unique) }
# A first-run value the manuscript uses on purpose: 0.003, the reading error of the GLoRE figure
# (docs/related-work-hkg-comparison.md), which only coincides with a first-run confidence bound. Since revision 5 the
# manuscript has no result that was not rerun (the Study 2 pilot and the language-model attempt were removed).
$carried = @("0.003")
$newSet = [System.Collections.Generic.HashSet[string]]::new([string[]](Get-Nums ($newRows -join "`n")))
$superseded = @(Get-Nums ($oldRows -join "`n") | Where-Object { -not $newSet.Contains($_) -and $carried -notcontains $_ })

$doc = @"
# Paper 1 results: from-scratch rerun on one RTX 5070 (manuscript source document)

Every run result in ``papers/preserve_vs_reify/preserve_vs_reify.tex`` (revision 5, 2026-11-28) comes from this
document. The document is generated from the run artifacts by ``.harness/scripts/paper1_results_doc.ps1``; do not edit it
by hand (docs/charter.md, 2026-11-27).

## Provenance

- Runs: branch ``rerun-results`` of github.com/booobing/preserve-do-not-reify, commit 12fe14c, written by
  ``.harness/scripts/rerun_paper1.py`` on the second machine (``machine.txt``: NVIDIA GeForce RTX 5070, 12 GB,
  driver 610.88). The driver ran from 2026-11-13 to 2026-11-24 with ``--step-sleep-ms 0``; PyTorch 2.10.0+cu130.
- Copied unchanged to ``results/paper1_rtx5070/`` (364 files, 6.9 MB): Study 1 (``hnn_ontology_encoder_v2``), its
  statistics (``hnn_ontology_paper1_stats``, written by ``paper1_statistics.py`` on that machine), the Study 1 probe
  (``hnn_ontology_representation_split``), Study 2 (``stare_input_representation_v1/judged``), Study 3
  (``stare_native_encoder_v1/judged``), HAHE (``hahe_same_harness_v1/judged``) and JF17K
  (``second_dataset_v1/judged_jf17k``).
- The 11 verdicts of Studies 1-3 and the HAHE comparison equal the verdicts of the first runs on the RTX 3060 Ti.
  Study 1 ``reified_binary`` values differ across the two GPUs (``hyper`` values do not); the same GPU repeats a run
  exactly (docs/checkpoints.md, 2026-11-27).
- JF17K (docs/charter-second-dataset-v1.md §9, frozen in the event log on 2026-11-05 before any judged run and
  committed in 07439de3d on 2026-11-10, before this rerun started): 5 arms x seeds 1-5, 401 epochs, cleaned split of
  StarE b294b9e2, ``--use-test``, two-sided rule, no reproduction check. The run here is the first complete one.
  Recorded after the run, departures from §9: it ran on the second machine; the pause between optimiser steps was
  0 ms instead of 150 ms, as in every run of this rerun (the plans of Studies 2 and 3 and HAHE also set 150 ms, a
  guard against the first machine's power resets; it does not enter the computation); the first machine's run,
  stopped on 2026-11-10 after 8 of its 25 runs had finished, is not used; the commands came from
  ``rerun_paper1.py``, not ``run_stare_judged.ps1``. As charter §10 records, before judging the test metrics of one
  arm (``native_hyper``) and one seed (seed 1) of that stopped run were printed into a log by another experiment that
  reused that run's checkpoint, and partly read; arms, seeds, budget and rule were not changed. Because K1 is ``no_consistent_order``, §9 confines the
  claim to WD50K(100) and qualifier-dense data; the result is reported as it is.

## How this document was made

``````
pwsh .harness/scripts/paper1_results_doc.ps1
``````

It runs ``paper1_numbers_extract.ps1`` and ``paper1_latex_rows.ps1`` on ``$NewRootShown`` and, for the last section only, on
``$OldRootShown``. Mapping check: on the stored 3060 Ti outputs the same two scripts reproduce all 51 table rows of the
2026-11-04 manuscript character for character, so every key points at the number the manuscript used. The JF17K rows
(revision 5) have no first-run counterpart; they read the same judgment fields as the Study 2 and 3 rows.

## Generated table rows and values (RTX 5070)

``````
$($newRows -join "`n")
``````

## Derived values

Every run result in the manuscript is in the section above. Derived in the text from those values, or protocol
arithmetic:

- 0.001: bound on |0.6541 - 0.654| = 0.0001 (port reproduction, Study 2).
- 0.125: sign-flip p of ``v2_combined`` completion acc@1 (0.1250 above; won on 4 of 5 seeds).
- 0.007 (HAHE own rule): 0.6766 - 0.670 = 0.0066, against the GLoRE authors' re-run read from their figure.
- 0.005 to 0.007: 0.6632 - 0.658 (MAYPL) = 0.0052 and 0.670 (HAHE) - 0.6632 = 0.0068.
- 0.007--0.011: the converged MRR gaps 0.0073 (Study 2), 0.0077 and 0.0110 (Study 3).
- 0.10 and 0.09: reified leads of 0.104 and 0.092 MRR at epochs 70 and 80 (Study 2 curve).
- 1.8: 24.4 / 13.7 s per epoch (Study 3, reified vs preserve); 2.7: (49.7 x 300) / (13.7 x 401) compute per run.
- 1.7, 1.5, 2.2: 970 / 569, 1,537 / 1,022 and 2,850 / 1,309 MB peak GPU memory.
- 17.5 million row updates: 401 epochs x about 43,700 queries per epoch at d = 200 (Studies 2 and 3 budget, not a
  measurement; docs/hnn-ontology-paper1-draft-en.md).
- JF17K data counts (61,400 training and 17,635 test statements, 31.0% with qualifiers, 25,093 entities, 494
  relations, no test main triple in training or validation): docs/charter-second-dataset-v1.md §8, counted by StarE's
  loader; 22,763 candidate entities and 35,270 test queries: ``run_config.json`` of each JF17K run.

Left out of the next section on purpose: 0.003, the reading error of the GLoRE figure, which equals a first-run
confidence bound only by coincidence.

## Superseded first-run values

$($superseded -join ", ")
"@
[System.IO.File]::WriteAllText((Join-Path (Get-Location) $Out), $doc.Replace("`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
"wrote $Out ($($newRows.Count) generated lines, $($superseded.Count) superseded values)"
