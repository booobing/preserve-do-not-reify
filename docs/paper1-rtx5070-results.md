# Paper 1 results: from-scratch rerun on one RTX 5070 (manuscript source document)

Every run result in `papers/preserve_vs_reify/preserve_vs_reify.tex` (revision 5, 2026-11-28) comes from this
document. The document is generated from the run artifacts by `.harness/scripts/paper1_results_doc.ps1`; do not edit it
by hand (docs/charter.md, 2026-11-27).

## Provenance

- Runs: branch `rerun-results` of github.com/booobing/preserve-do-not-reify, commit 12fe14c, written by
  `.harness/scripts/rerun_paper1.py` on the second machine (`machine.txt`: NVIDIA GeForce RTX 5070, 12 GB,
  driver 610.88). The driver ran from 2026-11-13 to 2026-11-24 with `--step-sleep-ms 0`; PyTorch 2.10.0+cu130.
- Copied unchanged to `results/paper1_rtx5070/` (364 files, 6.9 MB): Study 1 (`hnn_ontology_encoder_v2`), its
  statistics (`hnn_ontology_paper1_stats`, written by `paper1_statistics.py` on that machine), the Study 1 probe
  (`hnn_ontology_representation_split`), Study 2 (`stare_input_representation_v1/judged`), Study 3
  (`stare_native_encoder_v1/judged`), HAHE (`hahe_same_harness_v1/judged`) and JF17K
  (`second_dataset_v1/judged_jf17k`).
- The 11 verdicts of Studies 1-3 and the HAHE comparison equal the verdicts of the first runs on the RTX 3060 Ti.
  Study 1 `reified_binary` values differ across the two GPUs (`hyper` values do not); the same GPU repeats a run
  exactly (docs/checkpoints.md, 2026-11-27).
- JF17K (docs/charter-second-dataset-v1.md §9, frozen in the event log on 2026-11-05 before any judged run and
  committed in 07439de3d on 2026-11-10, before this rerun started): 5 arms x seeds 1-5, 401 epochs, cleaned split of
  StarE b294b9e2, `--use-test`, two-sided rule, no reproduction check. The run here is the first complete one.
  Recorded after the run, departures from §9: it ran on the second machine; the pause between optimiser steps was
  0 ms instead of 150 ms, as in every run of this rerun (the plans of Studies 2 and 3 and HAHE also set 150 ms, a
  guard against the first machine's power resets; it does not enter the computation); the first machine's run,
  stopped on 2026-11-10 after 8 of its 25 runs had finished, is not used; the commands came from
  `rerun_paper1.py`, not `run_stare_judged.ps1`. As charter §10 records, before judging the test metrics of one
  arm (`native_hyper`) and one seed (seed 1) of that stopped run were printed into a log by another experiment that
  reused that run's checkpoint, and partly read; arms, seeds, budget and rule were not changed. Because K1 is `no_consistent_order`, §9 confines the
  claim to WD50K(100) and qualifier-dense data; the result is reported as it is.

## How this document was made

```
pwsh .harness/scripts/paper1_results_doc.ps1
```

It runs `paper1_numbers_extract.ps1` and `paper1_latex_rows.ps1` on `results/paper1_rtx5070` and, for the last section only, on
`outputs`. Mapping check: on the stored 3060 Ti outputs the same two scripts reproduce all 51 table rows of the
2026-11-04 manuscript character for character, so every key points at the number the manuscript used. The JF17K rows
(revision 5) have no first-run counterpart; they read the same judgment fields as the Study 2 and 3 rows.

## Generated table rows and values (RTX 5070)

```
%% tab:study1
Baseline & --- & recall@5 / acc@1 & \textbf{0.863 / 0.502} & 0.677 / 0.442 \\
A: inductive & evaluated facts' structure removed from training & recall@5 / acc@1 & \textbf{0.870 / 0.310} & 0.721 / 0.190 \\
B: head parity & control reads through the same output head & recall@5 / acc@1 & \textbf{0.863 / 0.502} & 0.703 / 0.415 \\
C: frozen text & frozen multilingual sentence encoder & recall@5 / acc@1 & \textbf{0.846 / 0.405} & 0.612 / 0.256 \\
D: real data & WD50K(100), inductive, matched head & MRR / Hits@10 & \textbf{0.147 / 0.289} & 0.118 / 0.215 \\
A+B+C (reported) & three synthetic controls together; pre-specified as report-only & recall@5 / acc@1 & \textbf{0.815 / 0.234} & 0.583 / 0.169 \\
Depth + parity & control has 4 layers, +14\% parameters, matched head & recall@5 / acc@1 & \textbf{0.863 / 0.502} & 0.621 / 0.381 \\
%% tab:stats
Baseline & recall@5 & +0.186 [+0.129, +0.244] & 9.02 & 0.009 & 4.03 \\
Baseline & acc@1 & +0.059 [+0.040, +0.079] & 8.37 & 0.011 & 3.74 \\
A: inductive & recall@5 & +0.149 [+0.084, +0.214] & 6.37 & 0.019 & 2.85 \\
A: inductive & acc@1 & +0.120 [+0.074, +0.166] & 7.25 & 0.015 & 3.24 \\
B: head parity & recall@5 & +0.161 [+0.036, +0.286] & 3.57 & 0.070 & 1.60 \\
B: head parity & acc@1 & +0.086 [+0.058, +0.115] & 8.50 & 0.011 & 3.80 \\
C: frozen text & recall@5 & +0.234 [+0.028, +0.440] & 3.16 & 0.070 & 1.41 \\
C: frozen text & acc@1 & +0.149 [+0.114, +0.185] & 11.71 & 0.004 & 5.24 \\
D: real data & MRR & +0.029 [+0.022, +0.036] & 11.98 & 0.004 & 5.36 \\
D: real data & Hits@10 & +0.074 [+0.065, +0.083] & 22.26 & $<$0.001 & 9.96 \\
A+B+C & recall@5 & +0.232 [+0.079, +0.386] & 4.20 & 0.055 & 1.88 \\
A+B+C & acc@1 & +0.064 [$-$0.006, +0.135] & 2.54 & 0.070 & 1.14 \\
Depth + parity & recall@5 & +0.243 [+0.117, +0.368] & 5.36 & 0.029 & 2.40 \\
Depth + parity & acc@1 & +0.120 [+0.073, +0.168] & 7.06 & 0.015 & 3.16 \\
%% tab:std
\multirow{2}{*}{Study 2 (StarE)} & native graph & \textbf{0.6541 $\pm$ 0.0011} & \textbf{0.5869} & \textbf{0.7768} & 5/5, 5/5 \\
& \reif & 0.6468 $\pm$ 0.0020 & 0.5792 & 0.7711 & --- \\
\multirow{3}{*}{Study 3 (ours)} & \hyper & \textbf{0.6632 $\pm$ 0.0023} & \textbf{0.6008} & \textbf{0.7781} & 5/5, 5/5 (both) \\
& \reif & 0.6555 $\pm$ 0.0011 & 0.5928 & 0.7698 & --- \\
& \prune & 0.6522 $\pm$ 0.0030 & 0.5858 & 0.7721 & --- \\
\multicolumn{2}{@{}l}{Study 2: \reif\ $-$ native} & \multicolumn{4}{l}{$-0.0073$ [$-0.0095$, $-0.0051$]; \ $-0.0057$ [$-0.0088$, $-0.0025$]} \\
\multicolumn{2}{@{}l}{Study 3: \reif\ $-$ \hyper} & \multicolumn{4}{l}{$-0.0077$ [$-0.0096$, $-0.0058$]; \ $-0.0083$ [$-0.0119$, $-0.0048$]} \\
\multicolumn{2}{@{}l}{Study 3: \prune\ $-$ \hyper} & \multicolumn{4}{l}{$-0.0110$ [$-0.0166$, $-0.0053$]; \ $-0.0060$ [$-0.0107$, $-0.0013$]} \\
%% tab:jf17k
\multirow{2}{*}{Study 2 (StarE)} & native graph & \textbf{0.3800 $\pm$ 0.0010} & \textbf{0.2818} & \textbf{0.5823} & 3/5, 5/5 \\
& \reif & 0.3785 $\pm$ 0.0021 & 0.2814 & 0.5745 & 2/5, 0/5 \\
\multirow{3}{*}{Study 3 (ours)} & \hyper & \textbf{0.3787 $\pm$ 0.0020} & \textbf{0.2819} & \textbf{0.5775} & 4/5, 5/5 vs \reif; 5/5, 5/5 vs \prune \\
& \reif & 0.3765 $\pm$ 0.0015 & 0.2809 & 0.5727 & 1/5, 0/5 \\
& \prune & 0.3745 $\pm$ 0.0020 & 0.2784 & 0.5723 & 0/5, 0/5 \\
\multicolumn{2}{@{}l}{Study 2: \reif\ $-$ native} & \multicolumn{4}{l}{$-0.0015$ [$-0.0041$, $+0.0011$]; \ $-0.0077$ [$-0.0125$, $-0.0030$]} \\
\multicolumn{2}{@{}l}{Study 3: \reif\ $-$ \hyper} & \multicolumn{4}{l}{$-0.0022$ [$-0.0048$, $+0.0004$]; \ $-0.0048$ [$-0.0076$, $-0.0020$]} \\
\multicolumn{2}{@{}l}{Study 3: \prune\ $-$ \hyper} & \multicolumn{4}{l}{$-0.0042$ [$-0.0061$, $-0.0022$]; \ $-0.0051$ [$-0.0099$, $-0.0003$]} \\
%% tab:position (our rows)
StarE native graph, our run (5 seeds) & 0.6541 & 0.7768 & Study 2 \\
StarE reified graph (5 seeds) & 0.6468 & 0.7711 & Study 2 \\
Our encoder, \prune\ (5 seeds) & 0.6522 & 0.7721 & Study 3 \\
Our encoder, \reif\ (5 seeds) & 0.6555 & 0.7698 & Study 3 \\
Our encoder, \hyper\ (5 seeds) & 0.6632 & 0.7781 & Study 3 \\
HAHE, our run on the same pipeline (5 seeds)\tnote{b} & 0.6772 & 0.7939 & This paper \\
%% tab:hahe
MRR & 0.6632 $\pm$ 0.0023 & \textbf{0.6772 $\pm$ 0.0010} & $+0.0140$ [$+0.0105$, $+0.0176$] & 5/5 \\
Hits@10 & 0.7781 $\pm$ 0.0019 & \textbf{0.7939 $\pm$ 0.0011} & $+0.0158$ [$+0.0143$, $+0.0173$] & 5/5 \\
Hits@1 & 0.6008 & \textbf{0.6138} & $+0.0130$ & 5/5 \\
Mean rank\tnote{a} & \textbf{356.0} & 409.5 & $+53.5$ & 0/5 \\
Object MRR & \textbf{0.6737} & 0.6708 & $-0.0029$ & 1/5 \\
Subject MRR & 0.6527 & \textbf{0.6836} & $+0.0309$ & 5/5 \\
%% appendix: Study 2 and 3 per seed
1 & 0.6534 / 0.7745 & 0.6437 / 0.7678 & 0.6621 / 0.7803 & 0.6555 / 0.7693 & 0.6529 / 0.7738 \\
2 & 0.6528 / 0.7767 & 0.6468 / 0.7735 & 0.6617 / 0.7767 & 0.6551 / 0.7702 & 0.6501 / 0.7715 \\
3 & 0.6555 / 0.7774 & 0.6479 / 0.7690 & 0.6645 / 0.7781 & 0.6551 / 0.7664 & 0.6493 / 0.7709 \\
4 & 0.6548 / 0.7793 & 0.6470 / 0.7720 & 0.6610 / 0.7758 & 0.6545 / 0.7706 & 0.6569 / 0.7754 \\
5 & 0.6541 / 0.7759 & 0.6489 / 0.7732 & 0.6667 / 0.7797 & 0.6573 / 0.7724 & 0.6518 / 0.7688 \\
%% appendix: HAHE per seed
1 & 0.6621 / 0.7803 & 0.6763 / 0.7941 & 0.6758 & 0.6725 / 0.6689 & 0.6517 / 0.6836 \\
2 & 0.6617 / 0.7767 & 0.6785 / 0.7928 & 0.6778 & 0.6742 / 0.6722 & 0.6493 / 0.6848 \\
3 & 0.6645 / 0.7781 & 0.6760 / 0.7944 & 0.6754 & 0.6741 / 0.6689 & 0.6549 / 0.6831 \\
4 & 0.6610 / 0.7758 & 0.6778 / 0.7928 & 0.6770 & 0.6725 / 0.6733 & 0.6494 / 0.6823 \\
5 & 0.6667 / 0.7797 & 0.6774 / 0.7954 & 0.6768 & 0.6751 / 0.6707 & 0.6582 / 0.6841 \\
%% appendix: JF17K per seed
1 & 0.3789 / 0.5831 & 0.3802 / 0.5768 & 0.3768 / 0.5752 & 0.3762 / 0.5708 & 0.3737 / 0.5675 \\
2 & 0.3789 / 0.5764 & 0.3759 / 0.5748 & 0.3813 / 0.5760 & 0.3760 / 0.5712 & 0.3782 / 0.5746 \\
3 & 0.3809 / 0.5838 & 0.3810 / 0.5733 & 0.3777 / 0.5762 & 0.3778 / 0.5749 & 0.3732 / 0.5744 \\
4 & 0.3802 / 0.5820 & 0.3780 / 0.5724 & 0.3803 / 0.5816 & 0.3782 / 0.5743 & 0.3736 / 0.5712 \\
5 & 0.3809 / 0.5861 & 0.3774 / 0.5753 & 0.3773 / 0.5783 & 0.3744 / 0.5722 & 0.3739 / 0.5741 \\
%% inline values
s2 port delta = 0.0001
s3 hyper - s2 native = 0.0091
own rule - 0.670 = 0.0066; own rule mean = 0.6766
s2 p mrr = 0.0008; s3r p = 0.0004; s3p p = 0.0059
s3 at e50: hyper 0.586 prune 0.470
s2 reified lead at e70 0.104, e80 0.092
compute s/epoch: S2 native 27.3, S2 reified 21.5, S3 hyper 13.7, S3 reified 24.4, HAHE 49.7
S3 reified/hyper time = 1.786; HAHE/hyper compute per run (300 vs 401 epochs) = 2.715
peak MB: S1 reified 970 hyper 569; S2 reified 1537 native 1022; S3 reified 2850 hyper 1309; HAHE 4023
flat_text C: recall@5 0.897 acc@1 0.234
probe means (retrieval_hit@5 / encoder_acc@1 / memory_acc@1): hyper 0.486 / 0.746 / 0.528; reified 0.311 / 0.754 / 0.438; flat_text 0.890 / 0.345 / 0.370
Study 1 completion gaps (acc@1; D: MRR): baseline +0.059, A +0.120, B +0.086, C +0.149, A+B+C +0.064, depth +0.120, D +0.029
Study 1 wins (retrieval or MRR / completion): v1_baseline 5/5, v2a_inductive 5/5, v2b_head 5/5, v2c_text 5/5, v2d_real 5/5, v2_combined 5/4, v2e_depth_parity 5/5
Holm-significant pairs: 10/14
Study 1 sign-flip p: v1_baseline retrieval.recall@5 0.0625, v1_baseline completion.acc@1 0.0625, v2a_inductive retrieval.recall@5 0.0625, v2a_inductive completion.acc@1 0.0625, v2b_head retrieval.recall@5 0.0625, v2b_head completion.acc@1 0.0625, v2c_text retrieval.recall@5 0.0625, v2c_text completion.acc@1 0.0625, v2d_real completion.mrr 0.0625, v2d_real completion.acc@10 0.0625, v2_combined retrieval.recall@5 0.0625, v2_combined completion.acc@1 0.1250, v2e_depth_parity retrieval.recall@5 0.0625, v2e_depth_parity completion.acc@1 0.0625
Study 2 curve (reified - native, seed means): e10 +0.095, e20 +0.065, e30 -0.006, e40 -0.055, e50 -0.043, e60 +0.042, e70 +0.104, e80 +0.092, e90 +0.060, e100 +0.033, e110 +0.012, e120 +0.004, e130 -0.002, e140 -0.005, e150 -0.006, e160 -0.008, e170 -0.009, e180 -0.009, e190 -0.010, e200 -0.009
Study 3 curve (reified - preserve, seed means): e10 -0.001, e20 -0.001, e30 +0.029, e40 -0.000, e50 -0.006, e60 -0.007, e70 -0.006, e80 -0.007, e90 -0.005, e100 -0.005, e110 -0.006, e120 -0.006, e130 -0.006, e140 -0.007, e150 -0.006, e160 -0.006, e170 -0.007, e180 -0.004, e190 -0.007, e200 -0.005
HAHE curve (seed means): e10 0.5917, e20 0.6664, e30 0.6659, e40 0.6727, e50 0.6753, e60 0.6766, e70 0.6778, e80 0.6770, e90 0.6782, e100 0.6773, e300 0.6772
Resumed runs: s2.hyper.seed3.resumed_from = 375 (summary.resumed=True)
JF17K verdicts: K1 StarE no_consistent_order, K2 native_hyper_wins, K3 native_hyper_wins
JF17K paired p (MRR / Hits@10): K1 0.1897 / 0.0109; K2 0.0819 / 0.0091; K3 0.0039 / 0.0421
JF17K paired MRR differences at 4 places: K1 -0.0015, K2 -0.0022, K3 -0.0042; Hits@1 wins (other/base/ties): K1 3/2/0, K2 2/3/0, K3 0/5/0
JF17K mean rank (lower is better): K1 native 592.9 vs reified 579.6, reified lower on 4/5; K2 preserve 575.5 vs reify 690.8, preserve lower on 5/5; K3 preserve vs prune 667.7, preserve lower on 5/5
hyper vs GLoRE-read HAHE 0.670: 0.0068; vs MAYPL 0.658: 0.0052
```

## Derived values

Every run result in the manuscript is in the section above. Derived in the text from those values, or protocol
arithmetic:

- 0.001: bound on |0.6541 - 0.654| = 0.0001 (port reproduction, Study 2).
- 0.125: sign-flip p of `v2_combined` completion acc@1 (0.1250 above; won on 4 of 5 seeds).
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
  loader; 22,763 candidate entities and 35,270 test queries: `run_config.json` of each JF17K run.

Left out of the next section on purpose: 0.003, the reading error of the GLoRE figure, which equals a first-run
confidence bound only by coincidence.

## Superseded first-run values

0.0017, 0.0024, 0.0026, 0.0028, 0.0031, 0.0034, 0.0043, 0.0065, 0.0067, 0.0069, 0.0078, 0.0087, 0.0092, 0.0103, 0.0104, 0.0106, 0.0127, 0.0129, 0.0135, 0.016, 0.0168, 0.0170, 0.0171, 0.020, 0.021, 0.0210, 0.027, 0.0305, 0.039, 0.044, 0.046, 0.047, 0.051, 0.054, 0.056, 0.078, 0.080, 0.089, 0.093, 0.098, 0.100, 0.101, 0.102, 0.109, 0.110, 0.121, 0.127, 0.139, 0.154, 0.160, 0.164, 0.178, 0.181, 0.191, 0.193, 0.194, 0.210, 0.212, 0.233, 0.236, 0.251, 0.262, 0.265, 0.280, 0.282, 0.332, 0.400, 0.403, 0.421, 0.424, 0.459, 0.469, 0.5809, 0.585, 0.587, 0.5871, 0.5891, 0.5923, 0.5942, 0.6025, 0.605, 0.6152, 0.6458, 0.6485, 0.6487, 0.6496, 0.6504, 0.6510, 0.6519, 0.6525, 0.6539, 0.6542, 0.6553, 0.6556, 0.6559, 0.6561, 0.6566, 0.6568, 0.6578, 0.6588, 0.6589, 0.6604, 0.6648, 0.6649, 0.6651, 0.6655, 0.6657, 0.6672, 0.6706, 0.6719, 0.672, 0.6721, 0.6723, 0.6726, 0.6728, 0.6730, 0.6756, 0.6757, 0.6764, 0.6765, 0.6769, 0.6771, 0.6775, 0.6776, 0.6777, 0.6783, 0.6784, 0.6789, 0.6790, 0.6807, 0.6813, 0.6822, 0.6837, 0.6844, 0.6845, 0.6871, 0.699, 0.723, 0.734, 0.7662, 0.7679, 0.7686, 0.7687, 0.7691, 0.7699, 0.7705, 0.7708, 0.7712, 0.7714, 0.7725, 0.7727, 0.7731, 0.7751, 0.7753, 0.7760, 0.7764, 0.7766, 0.7777, 0.7785, 0.7786, 0.7902, 0.7945, 0.7947, 0.7948, 0.7967, 0.7974, 1.296, 1.31, 1.64, 11.97, 114.3, 14.28, 15.72, 2.15, 2.17, 2.591, 2.63, 2.93, 2.94, 3.02, 3.03, 3.32, 3.67, 3.88, 33.0, 357.3, 36.1, 4.80, 4.86, 411.9, 42.8, 47.2, 5.35, 5.89, 54.6, 6.39, 6.57, 6.74, 6.78, 7.03, 7.43, 8.67