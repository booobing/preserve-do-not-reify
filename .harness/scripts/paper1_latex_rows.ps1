param([Parameter(Mandatory)] [string]$Tsv)
# Emits the Paper 1 manuscript's table rows and inline values from a paper1_numbers_extract.ps1 TSV.
# Formatting copies the manuscript; run on the stored 3060 Ti outputs it reproduces the 2026-11-04 tables
# exactly, which is the check that every key maps to the right number (docs/charter.md, 2026-11-27).
#   pwsh .harness/scripts/paper1_latex_rows.ps1 -Tsv <tsv>
# Read-only; safe while a GPU run holds LONG_RUN.lock.
$ErrorActionPreference = "Stop"
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$N = @{}; foreach ($l in [System.IO.File]::ReadAllLines($Tsv)) { $k, $v = $l.Split("`t", 2); $N[$k] = $v }
function V($k) { if (-not $N.ContainsKey($k)) { throw "missing key $k" }; [double]::Parse($N[$k], $inv) }
function F($k, $d) { (V $k).ToString("F$d", $inv) }
function S($k, $d) { $x = V $k; $a = [Math]::Abs($x).ToString("F$d", $inv); if ($x -lt 0) { "-$a" } else { "+$a" } }
function M($k, $d) { $s = S $k $d; "`$$s`$" }   # math-mode signed
function T($k, $d) { $s = S $k $d; if ($s.StartsWith("-")) { "`$-`$" + $s.Substring(1) } else { $s } }   # text-mode signed, proper minus
function P($k) { $x = V $k; if ($x -lt 0.0005) { '$<$0.001' } else { $x.ToString("F3", $inv) } }

"%% tab:study1"
$rows = @(
  @("Baseline & --- & recall@5 / acc@1", "v1_baseline", "retrieval.recall@5", "completion.acc@1"),
  @("A: inductive & evaluated facts' structure removed from training & recall@5 / acc@1", "v2a_inductive", "retrieval.recall@5", "completion.acc@1"),
  @("B: head parity & control reads through the same output head & recall@5 / acc@1", "v2b_head", "retrieval.recall@5", "completion.acc@1"),
  @("C: frozen text & frozen multilingual sentence encoder & recall@5 / acc@1", "v2c_text", "retrieval.recall@5", "completion.acc@1"),
  @("D: real data & WD50K(100), inductive, matched head & MRR / Hits@10", "v2d_real", "completion.mrr", "completion.acc@10"),
  @("A+B+C (reported) & three synthetic controls together; pre-specified as report-only & recall@5 / acc@1", "v2_combined", "retrieval.recall@5", "completion.acc@1"),
  @("Depth + parity & control has 4 layers, +14\% parameters, matched head & recall@5 / acc@1", "v2e_depth_parity", "retrieval.recall@5", "completion.acc@1")
)
foreach ($r in $rows) {
  $f = $r[1]
  "$($r[0]) & \textbf{$(F "s1.$f.$($r[2]).prop_mean" 3) / $(F "s1.$f.$($r[3]).prop_mean" 3)} & $(F "s1.$f.$($r[2]).ctrl_mean" 3) / $(F "s1.$f.$($r[3]).ctrl_mean" 3) \\"
}

"%% tab:stats"
$names = @{ v1_baseline = "Baseline"; v2a_inductive = "A: inductive"; v2b_head = "B: head parity"; v2c_text = "C: frozen text"; v2d_real = "D: real data"; v2_combined = "A+B+C"; v2e_depth_parity = "Depth + parity" }
$mnames = @{ "retrieval.recall@5" = "recall@5"; "completion.acc@1" = "acc@1"; "completion.mrr" = "MRR"; "completion.acc@10" = "Hits@10" }
foreach ($r in $rows) {
  foreach ($m in $r[2], $r[3]) {
    $k = "s1stats.$($r[1]).$m"
    "$($names[$r[1]]) & $($mnames[$m]) & $(T "$k.mean_diff" 3) [$(T "$k.ci_lo" 3), $(T "$k.ci_hi" 3)] & $(F "$k.t" 2) & $(P "$k.p_holm") & $(F "$k.dz" 2) \\"
  }
}

"%% tab:std"
function W($t, $m) { $w = $N["$t.wins.$m"].Split("/"); $w }
$sw = W "s2" "mrr"; $sw10 = W "s2" "hits_at10"
"\multirow{2}{*}{Study 2 (StarE)} & native graph & \textbf{$(F 's2.hyper.mrr.mean' 4) `$\pm`$ $(F 's2.hyper.mrr.sd' 4)} & \textbf{$(F 's2.hyper.hits_at1.mean' 4)} & \textbf{$(F 's2.hyper.hits_at10.mean' 4)} & $($sw[1])/5, $($sw10[1])/5 \\"
"& \reif & $(F 's2.reified.mrr.mean' 4) `$\pm`$ $(F 's2.reified.mrr.sd' 4) & $(F 's2.reified.hits_at1.mean' 4) & $(F 's2.reified.hits_at10.mean' 4) & --- \\"
$rw = W "s3r" "mrr"; $rw10 = W "s3r" "hits_at10"; $pw = W "s3p" "mrr"; $pw10 = W "s3p" "hits_at10"
"\multirow{3}{*}{Study 3 (ours)} & \hyper & \textbf{$(F 's3r.native_hyper.mrr.mean' 4) `$\pm`$ $(F 's3r.native_hyper.mrr.sd' 4)} & \textbf{$(F 's3r.native_hyper.hits_at1.mean' 4)} & \textbf{$(F 's3r.native_hyper.hits_at10.mean' 4)} & $(if ($rw[1] -eq $pw[1] -and $rw10[1] -eq $pw10[1]) { "$($rw[1])/5, $($rw10[1])/5 (both)" } else { "$($rw[1])/5, $($rw10[1])/5 vs \reif; $($pw[1])/5, $($pw10[1])/5 vs \prune" }) \\"
"& \reif & $(F 's3r.native_reified.mrr.mean' 4) `$\pm`$ $(F 's3r.native_reified.mrr.sd' 4) & $(F 's3r.native_reified.hits_at1.mean' 4) & $(F 's3r.native_reified.hits_at10.mean' 4) & --- \\"
"& \prune & $(F 's3p.native_prune.mrr.mean' 4) `$\pm`$ $(F 's3p.native_prune.mrr.sd' 4) & $(F 's3p.native_prune.hits_at1.mean' 4) & $(F 's3p.native_prune.hits_at10.mean' 4) & --- \\"
foreach ($x in @(@("Study 2: \reif\ `$-`$ native", "s2"), @("Study 3: \reif\ `$-`$ \hyper", "s3r"), @("Study 3: \prune\ `$-`$ \hyper", "s3p"))) {
  $t = $x[1]
  "\multicolumn{2}{@{}l}{$($x[0])} & \multicolumn{4}{l}{$(M "$t.diff.mrr.mean" 4) [$(M "$t.diff.mrr.lo" 4), $(M "$t.diff.mrr.hi" 4)]; \ $(M "$t.diff.hits_at10.mean" 4) [$(M "$t.diff.hits_at10.lo" 4), $(M "$t.diff.hits_at10.hi" 4)]} \\"
}

"%% tab:jf17k"
# Only the RTX 5070 tree has JF17K judgments (charter-second-dataset-v1 §9); skip the rows where they are absent.
$jk = $N.ContainsKey("jk1.verdict") -and $N.ContainsKey("jk2.verdict") -and $N.ContainsKey("jk3.verdict")
function Bo($k, $others, $sdk = "") { $s = F $k 4; if ($sdk) { $s = "$s `$\pm`$ $(F $sdk 4)" }; if (@($others | Where-Object { (V $_) -ge (V $k) }).Count -eq 0) { "\textbf{$s}" } else { $s } }   # bold the strict best of a block
if ($jk) {
  # K2 and K3 share the preserve arm; its per-seed values must be the same in both judgments.
  foreach ($s in 1..5) { foreach ($m in "mrr", "hits_at1", "hits_at10") { if ((V "jk2.native_hyper.$m.seed$s") -ne (V "jk3.native_hyper.$m.seed$s")) { throw "jk2 and jk3 disagree on native_hyper $m seed $s" } } }
  $kw = W "jk1" "mrr"; $kw10 = W "jk1" "hits_at10"; $k2 = W "jk2" "mrr"; $k210 = W "jk2" "hits_at10"; $k3 = W "jk3" "mrr"; $k310 = W "jk3" "hits_at10"
  "\multirow{2}{*}{Study 2 (StarE)} & native graph & $(Bo 'jk1.hyper.mrr.mean' 'jk1.reified.mrr.mean' 'jk1.hyper.mrr.sd') & $(Bo 'jk1.hyper.hits_at1.mean' 'jk1.reified.hits_at1.mean') & $(Bo 'jk1.hyper.hits_at10.mean' 'jk1.reified.hits_at10.mean') & $($kw[1])/5, $($kw10[1])/5 \\"
  "& \reif & $(Bo 'jk1.reified.mrr.mean' 'jk1.hyper.mrr.mean' 'jk1.reified.mrr.sd') & $(Bo 'jk1.reified.hits_at1.mean' 'jk1.hyper.hits_at1.mean') & $(Bo 'jk1.reified.hits_at10.mean' 'jk1.hyper.hits_at10.mean') & $($kw[0])/5, $($kw10[0])/5 \\"
  $ours = @{ h = "jk2.native_hyper"; r = "jk2.native_reified"; p = "jk3.native_prune" }
  function Ob($who, $m, $sd = $false) { $rest = @($ours.Keys | Where-Object { $_ -ne $who } | ForEach-Object { "$($ours[$_]).$m.mean" }); Bo "$($ours[$who]).$m.mean" $rest $(if ($sd) { "$($ours[$who]).$m.sd" } else { "" }) }
  "\multirow{3}{*}{Study 3 (ours)} & \hyper & $(Ob 'h' 'mrr' $true) & $(Ob 'h' 'hits_at1') & $(Ob 'h' 'hits_at10') & $($k2[1])/5, $($k210[1])/5 vs \reif; $($k3[1])/5, $($k310[1])/5 vs \prune \\"
  "& \reif & $(Ob 'r' 'mrr' $true) & $(Ob 'r' 'hits_at1') & $(Ob 'r' 'hits_at10') & $($k2[0])/5, $($k210[0])/5 \\"
  "& \prune & $(Ob 'p' 'mrr' $true) & $(Ob 'p' 'hits_at1') & $(Ob 'p' 'hits_at10') & $($k3[0])/5, $($k310[0])/5 \\"
  foreach ($x in @(@("Study 2: \reif\ `$-`$ native", "jk1"), @("Study 3: \reif\ `$-`$ \hyper", "jk2"), @("Study 3: \prune\ `$-`$ \hyper", "jk3"))) {
    $t = $x[1]
    "\multicolumn{2}{@{}l}{$($x[0])} & \multicolumn{4}{l}{$(M "$t.diff.mrr.mean" 4) [$(M "$t.diff.mrr.lo" 4), $(M "$t.diff.mrr.hi" 4)]; \ $(M "$t.diff.hits_at10.mean" 4) [$(M "$t.diff.hits_at10.lo" 4), $(M "$t.diff.hits_at10.hi" 4)]} \\"
  }
}

"%% tab:position (our rows)"
"StarE native graph, our run (5 seeds) & $(F 's2.hyper.mrr.mean' 4) & $(F 's2.hyper.hits_at10.mean' 4) & Study 2 \\"
"StarE reified graph (5 seeds) & $(F 's2.reified.mrr.mean' 4) & $(F 's2.reified.hits_at10.mean' 4) & Study 2 \\"
"Our encoder, \prune\ (5 seeds) & $(F 's3p.native_prune.mrr.mean' 4) & $(F 's3p.native_prune.hits_at10.mean' 4) & Study 3 \\"
"Our encoder, \reif\ (5 seeds) & $(F 's3r.native_reified.mrr.mean' 4) & $(F 's3r.native_reified.hits_at10.mean' 4) & Study 3 \\"
"Our encoder, \hyper\ (5 seeds) & $(F 's3r.native_hyper.mrr.mean' 4) & $(F 's3r.native_hyper.hits_at10.mean' 4) & Study 3 \\"
"HAHE, our run on the same pipeline (5 seeds)\tnote{b} & $(F 'j3.hahe.mrr.mean' 4) & $(F 'j3.hahe.hits_at10.mean' 4) & This paper \\"

"%% tab:hahe"
$h = W "j3" "mrr"; $h10 = W "j3" "hits_at10"; $h1 = W "j3" "hits_at1"; $hmr = W "j3" "mr"
# HAHE ahead on mean rank = seeds where HAHE's rank is lower = base "wins" (index 1) on mr
"MRR & $(F 'j3.native_hyper.mrr.mean' 4) `$\pm`$ $(F 'j3.native_hyper.mrr.sd' 4) & \textbf{$(F 'j3.hahe.mrr.mean' 4) `$\pm`$ $(F 'j3.hahe.mrr.sd' 4)} & $(M 'j3.diff.mrr.mean' 4) [$(M 'j3.diff.mrr.lo' 4), $(M 'j3.diff.mrr.hi' 4)] & $($h[0])/5 \\"
"Hits@10 & $(F 'j3.native_hyper.hits_at10.mean' 4) `$\pm`$ $(F 'j3.native_hyper.hits_at10.sd' 4) & \textbf{$(F 'j3.hahe.hits_at10.mean' 4) `$\pm`$ $(F 'j3.hahe.hits_at10.sd' 4)} & $(M 'j3.diff.hits_at10.mean' 4) [$(M 'j3.diff.hits_at10.lo' 4), $(M 'j3.diff.hits_at10.hi' 4)] & $($h10[0])/5 \\"
"Hits@1 & $(F 'j3.native_hyper.hits_at1.mean' 4) & \textbf{$(F 'j3.hahe.hits_at1.mean' 4)} & $(M 'j3.diff.hits_at1.mean' 4) & $($h1[0])/5 \\"
"Mean rank\tnote{a} & \textbf{$(F 'j3.native_hyper.mr.mean' 1)} & $(F 'j3.hahe.mr.mean' 1) & $(M 'j3.diff.mr.mean' 1) & $($hmr[1])/5 \\"
$N["j3.diff.object"] = ((V 'j3.hahe.object_mrr') - (V 's3.native_hyper.object_mrr')).ToString("R", $inv)
$N["j3.diff.subject"] = ((V 'j3.hahe.subject_mrr') - (V 's3.native_hyper.subject_mrr')).ToString("R", $inv)
$oa = @(1..5 | Where-Object { (V "j3.hahe.seed$_.object_mrr") -gt (V "s3.native_hyper.seed$_.object_mrr") }).Count
$sa = @(1..5 | Where-Object { (V "j3.hahe.seed$_.subject_mrr") -gt (V "s3.native_hyper.seed$_.subject_mrr") }).Count
"Object MRR & \textbf{$(F 's3.native_hyper.object_mrr' 4)} & $(F 'j3.hahe.object_mrr' 4) & $(M 'j3.diff.object' 4) & $oa/5 \\"
"Subject MRR & $(F 's3.native_hyper.subject_mrr' 4) & \textbf{$(F 'j3.hahe.subject_mrr' 4)} & $(M 'j3.diff.subject' 4) & $sa/5 \\"

"%% appendix: Study 2 and 3 per seed"
foreach ($s in 1..5) {
  "$s & $(F "s2.hyper.mrr.seed$s" 4) / $(F "s2.hyper.hits_at10.seed$s" 4) & $(F "s2.reified.mrr.seed$s" 4) / $(F "s2.reified.hits_at10.seed$s" 4) & $(F "s3r.native_hyper.mrr.seed$s" 4) / $(F "s3r.native_hyper.hits_at10.seed$s" 4) & $(F "s3r.native_reified.mrr.seed$s" 4) / $(F "s3r.native_reified.hits_at10.seed$s" 4) & $(F "s3p.native_prune.mrr.seed$s" 4) / $(F "s3p.native_prune.hits_at10.seed$s" 4) \\"
}
"%% appendix: HAHE per seed"
foreach ($s in 1..5) {
  "$s & $(F "j3.native_hyper.mrr.seed$s" 4) / $(F "j3.native_hyper.hits_at10.seed$s" 4) & $(F "j3.hahe.mrr.seed$s" 4) / $(F "j3.hahe.hits_at10.seed$s" 4) & $(F "j3.hahe.seed$s.own_rule_mrr" 4) & $(F "s3.native_hyper.seed$s.object_mrr" 4) / $(F "j3.hahe.seed$s.object_mrr" 4) & $(F "s3.native_hyper.seed$s.subject_mrr" 4) / $(F "j3.hahe.seed$s.subject_mrr" 4) \\"
}

"%% appendix: JF17K per seed"
if ($jk) {
  foreach ($s in 1..5) {
    "$s & $(F "jk1.hyper.mrr.seed$s" 4) / $(F "jk1.hyper.hits_at10.seed$s" 4) & $(F "jk1.reified.mrr.seed$s" 4) / $(F "jk1.reified.hits_at10.seed$s" 4) & $(F "jk2.native_hyper.mrr.seed$s" 4) / $(F "jk2.native_hyper.hits_at10.seed$s" 4) & $(F "jk2.native_reified.mrr.seed$s" 4) / $(F "jk2.native_reified.hits_at10.seed$s" 4) & $(F "jk3.native_prune.mrr.seed$s" 4) / $(F "jk3.native_prune.hits_at10.seed$s" 4) \\"
  }
}

"%% inline values"
"s2 port delta = $([Math]::Abs((V 's2.hyper.mrr.mean') - 0.654).ToString('F4', $inv))"
"s3 hyper - s2 native = $(((V 's3r.native_hyper.mrr.mean') - (V 's2.hyper.mrr.mean')).ToString('F4', $inv))"
"own rule - 0.670 = $(((V 'j3.hahe.own_rule_mrr') - 0.670).ToString('F4', $inv)); own rule mean = $(F 'j3.hahe.own_rule_mrr' 4)"
"s2 p mrr = $(F 's2.diff.mrr.p' 4); s3r p = $(F 's3r.diff.mrr.p' 4); s3p p = $(F 's3p.diff.mrr.p' 4)"
"s3 at e50: hyper $(F 'curve.s3.hyper.e50' 3) prune $(F 'curve.s3.prune.e50' 3)"
"s2 reified lead at e70 $(F 'curve.s2.reified_minus_native.e70' 3), e80 $(F 'curve.s2.reified_minus_native.e80' 3)"
"compute s/epoch: S2 native $(F 's2.hyper.compute_s_per_epoch' 1), S2 reified $(F 's2.reified.compute_s_per_epoch' 1), S3 hyper $(F 's3.native_hyper.compute_s_per_epoch' 1), S3 reified $(F 's3.native_reified.compute_s_per_epoch' 1), HAHE $(F 'j3.hahe.compute_s_per_epoch' 1)"
"S3 reified/hyper time = $(((V 's3.native_reified.compute_s_per_epoch') / (V 's3.native_hyper.compute_s_per_epoch')).ToString('F3', $inv)); HAHE/hyper compute per run (300 vs 401 epochs) = $(((V 'j3.hahe.compute_s_per_epoch') * 300 / ((V 's3.native_hyper.compute_s_per_epoch') * 401)).ToString('F3', $inv))"
"peak MB: S1 reified $(F 's1.v2d_real.reified_binary.peak_vram_mb' 0) hyper $(F 's1.v2d_real.hyper.peak_vram_mb' 0); S2 reified $(F 's2.reified.peak_vram_mb' 0) native $(F 's2.hyper.peak_vram_mb' 0); S3 reified $(F 's3.native_reified.peak_vram_mb' 0) hyper $(F 's3.native_hyper.peak_vram_mb' 0); HAHE $(F 'j3.hahe.peak_vram_mb' 0)"
"flat_text C: recall@5 $(F 's1.v2c_text.flat_text.retrieval.recall@5.mean' 3) acc@1 $(F 's1.v2c_text.flat_text.completion.acc@1.mean' 3)"
"probe means (retrieval_hit@5 / encoder_acc@1 / memory_acc@1): hyper $(F 'probe.hyper.retrieval_hit@5' 3) / $(F 'probe.hyper.encoder_acc@1' 3) / $(F 'probe.hyper.memory_acc@1' 3); reified $(F 'probe.reified_binary.retrieval_hit@5' 3) / $(F 'probe.reified_binary.encoder_acc@1' 3) / $(F 'probe.reified_binary.memory_acc@1' 3); flat_text $(F 'probe.flat_text.retrieval_hit@5' 3) / $(F 'probe.flat_text.encoder_acc@1' 3) / $(F 'probe.flat_text.memory_acc@1' 3)"
"Study 1 completion gaps (acc@1; D: MRR): baseline $(S 's1.v1_baseline.completion.acc@1.gap' 3), A $(S 's1.v2a_inductive.completion.acc@1.gap' 3), B $(S 's1.v2b_head.completion.acc@1.gap' 3), C $(S 's1.v2c_text.completion.acc@1.gap' 3), A+B+C $(S 's1.v2_combined.completion.acc@1.gap' 3), depth $(S 's1.v2e_depth_parity.completion.acc@1.gap' 3), D $(S 's1.v2d_real.completion.mrr.gap' 3)"
"Study 1 wins (retrieval or MRR / completion): " + (($rows | ForEach-Object { "$($_[1]) $($N["s1.$($_[1]).$($_[2]).wins"])/$($N["s1.$($_[1]).$($_[3]).wins"])" }) -join ", ")
"Holm-significant pairs: $($N['s1stats.n_significant_holm'])/$($N['s1stats.n'])"
"Study 1 sign-flip p: " + (($rows | ForEach-Object { $r = $_; ($r[2], $r[3]) | ForEach-Object { "$($r[1]) $($_) $(F "s1stats.$($r[1]).$($_).signflip" 4)" } }) -join ", ")
"Study 2 curve (reified - native, seed means): " + ((@($N.Keys | Where-Object { $_ -like 'curve.s2.reified_minus_native.e*' } | Sort-Object { [int]($_ -replace '.*\.e', '') }) | ForEach-Object { "$($_ -replace '.*\.e', 'e') $(S $_ 3)" }) -join ", ")
"Study 3 curve (reified - preserve, seed means): " + ((@($N.Keys | Where-Object { $_ -like 'curve.s3.reified_minus_hyper.e*' } | Sort-Object { [int]($_ -replace '.*\.e', '') }) | ForEach-Object { "$($_ -replace '.*\.e', 'e') $(S $_ 3)" }) -join ", ")
"HAHE curve (seed means): " + ((@($N.Keys | Where-Object { $_ -like 'curve.j3.hahe.e*' } | Sort-Object { [int]($_ -replace '.*\.e', '') }) | ForEach-Object { "$($_ -replace '.*\.e', 'e') $(F $_ 4)" }) -join ", ")
"Resumed runs: " + ((@($N.Keys | Where-Object { $_ -like '*.resumed_from' } | Sort-Object) | ForEach-Object { "$_ = $($N[$_])" }) -join "; ")
if ($jk) {
  "JF17K verdicts: K1 StarE $($N['jk1.verdict']), K2 $($N['jk2.verdict']), K3 $($N['jk3.verdict'])"
  "JF17K paired p (MRR / Hits@10): K1 $(F 'jk1.diff.mrr.p' 4) / $(F 'jk1.diff.hits_at10.p' 4); K2 $(F 'jk2.diff.mrr.p' 4) / $(F 'jk2.diff.hits_at10.p' 4); K3 $(F 'jk3.diff.mrr.p' 4) / $(F 'jk3.diff.hits_at10.p' 4)"
  "JF17K paired MRR differences at 4 places: K1 $(S 'jk1.diff.mrr.mean' 4), K2 $(S 'jk2.diff.mrr.mean' 4), K3 $(S 'jk3.diff.mrr.mean' 4); Hits@1 wins (other/base/ties): K1 $($N['jk1.wins.hits_at1']), K2 $($N['jk2.wins.hits_at1']), K3 $($N['jk3.wins.hits_at1'])"
  # the judge counts the higher value as a win on every metric, so on mean rank "base wins" (index 1) = seeds where the control ranks lower (better)
  $r1 = W "jk1" "mr"; $r2 = W "jk2" "mr"; $r3 = W "jk3" "mr"
  "JF17K mean rank (lower is better): K1 native $(F 'jk1.hyper.mr.mean' 1) vs reified $(F 'jk1.reified.mr.mean' 1), reified lower on $($r1[1])/5; K2 preserve $(F 'jk2.native_hyper.mr.mean' 1) vs reify $(F 'jk2.native_reified.mr.mean' 1), preserve lower on $($r2[0])/5; K3 preserve vs prune $(F 'jk3.native_prune.mr.mean' 1), preserve lower on $($r3[0])/5"
}
"hyper vs GLoRE-read HAHE 0.670: $((0.670 - (V 's3r.native_hyper.mrr.mean')).ToString('F4', $inv)); vs MAYPL 0.658: $(((V 's3r.native_hyper.mrr.mean') - 0.658).ToString('F4', $inv))"
