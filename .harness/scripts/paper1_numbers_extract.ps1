param([Parameter(Mandatory)] [string]$Root, [string]$S1 = "")
# Prints "key<TAB>value" for every run-derived number the Paper 1 manuscript uses. Read-only, PowerShell only,
# so it can run while a GPU run holds LONG_RUN.lock. $Root has the outputs/ layout
# (hnn_ontology_encoder_v2, hnn_ontology_paper1_stats, stare_*_v1/judged, hahe_same_harness_v1/judged,
# hnn_ontology_representation_split):
#   pwsh .harness/scripts/paper1_numbers_extract.ps1 -Root results/paper1_rtx5070 > nums_5070.tsv
#   pwsh .harness/scripts/paper1_numbers_extract.ps1 -Root outputs > nums_3060.tsv
# Compute time per epoch (epoch_time_s - sleep_s, from metrics.jsonl) is in the "compute" rows.
$ErrorActionPreference = "Stop"
if (-not $S1) { $S1 = Join-Path $Root "hnn_ontology_encoder_v2" }
$inv = [System.Globalization.CultureInfo]::InvariantCulture
function J($p) { [System.IO.File]::ReadAllText($p) | ConvertFrom-Json }
function Emit($k, $v) { if ($v -is [double] -or $v -is [single] -or $v -is [decimal]) { $v = ([double]$v).ToString("R", $inv) }; "$k`t$v" }
function Mean($a) { ($a | Measure-Object -Average).Average }
function Sd($a) { $m = Mean $a; $n = @($a).Count; [Math]::Sqrt((($a | ForEach-Object { ($_ - $m) * ($_ - $m) }) | Measure-Object -Sum).Sum / ($n - 1)) }

# ---- Study 1
$factors = "v1_baseline","v2a_inductive","v2b_head","v2c_text","v2d_real","v2_combined","v2e_depth_parity"
foreach ($f in $factors) {
  $j = J (Join-Path $S1 "$f\judgment.json")
  Emit "s1.$f.verdict" $j.verdict; Emit "s1.$f.pair" "$($j.proposal) vs $($j.control)"
  foreach ($m in $j.metrics) {
    $ps = $j.per_seed | Sort-Object seed
    $p = @($ps | ForEach-Object { [double]$_.$m[0] }); $c = @($ps | ForEach-Object { [double]$_.$m[1] })
    Emit "s1.$f.$m.prop_mean" (Mean $p); Emit "s1.$f.$m.prop_sd" (Sd $p)
    Emit "s1.$f.$m.ctrl_mean" (Mean $c); Emit "s1.$f.$m.ctrl_sd" (Sd $c)
    Emit "s1.$f.$m.gap" ((Mean $p) - (Mean $c)); Emit "s1.$f.$m.wins" $j."wins_$m"
  }
}
foreach ($m in "retrieval.recall@5","completion.acc@1") {
  $g, $k = $m.Split(".")
  $v = @(Get-ChildItem (Join-Path $S1 "v2c_text\flat_text") -Directory | ForEach-Object { [double](J "$($_.FullName)\summary.json").$g.$k })
  Emit "s1.v2c_text.flat_text.$m.mean" (Mean $v); Emit "s1.v2c_text.flat_text.$m.n" $v.Count
}
foreach ($a in "hyper","reified_binary") {
  $v = @(Get-ChildItem (Join-Path $S1 "v2d_real\$a") -Directory | ForEach-Object { [double](J "$($_.FullName)\summary.json").peak_vram_mb })
  Emit "s1.v2d_real.$a.peak_vram_mb" (Mean $v)
}

# ---- Study 1 statistics
$st = J (Join-Path $Root "hnn_ontology_paper1_stats\stats.json")
Emit "s1stats.n_significant_holm" $st.n_significant_holm; Emit "s1stats.n" $st.n_comparisons
foreach ($r in $st.rows) {
  $k = "s1stats.$($r.factor).$($r.metric)"
  Emit "$k.mean_diff" $r.mean_diff; Emit "$k.ci_lo" $r.ci95[0]; Emit "$k.ci_hi" $r.ci95[1]; Emit "$k.t" $r.t
  Emit "$k.p_holm" $r.p_t_holm; Emit "$k.dz" $r.cohen_dz; Emit "$k.signflip" $r.p_signflip; Emit "$k.wins" $r.wins
}

# ---- StarE-pipeline judgments (Study 2, Study 3, HAHE)
$judg = @(
  @{ tag = "s2"; file = "stare_input_representation_v1\judged\judgment.json" },
  @{ tag = "s3r"; file = "stare_native_encoder_v1\judged\judgment_native_reified_vs_native_hyper.json" },
  @{ tag = "s3p"; file = "stare_native_encoder_v1\judged\judgment_native_prune_vs_native_hyper.json" },
  @{ tag = "j3"; file = "hahe_same_harness_v1\judged\judgment_hahe_vs_native_hyper.json" },
  # JF17K (charter-second-dataset-v1 §9): K1 StarE, K2 and K3 our encoder. Only the RTX 5070 tree has the judgments;
  # the first machine's run was stopped before judging, so these are skipped where the files are absent.
  @{ tag = "jk1"; file = "second_dataset_v1\judged_jf17k\judgment.json"; optional = $true },
  @{ tag = "jk2"; file = "second_dataset_v1\judged_jf17k\judgment_native_reified_vs_native_hyper.json"; optional = $true },
  @{ tag = "jk3"; file = "second_dataset_v1\judged_jf17k\judgment_native_prune_vs_native_hyper.json"; optional = $true }
)
$metrics = "mrr","hits_at 1","hits_at 3","hits_at 10","mr"
foreach ($x in $judg) {
  if ($x.optional -and -not (Test-Path (Join-Path $Root $x.file))) { continue }
  $j = J (Join-Path $Root $x.file); $t = $x.tag; $b = $j.arms.base; $o = $j.arms.other
  if (-not $b) { $wk = @($j.PSObject.Properties.Name | Where-Object { $_ -like "wins_*_ties" })[0]; $parts = $wk.Split("_"); $o = $parts[1]; $b = $parts[2] }  # older judgments have no "arms"
  Emit "$t.verdict" $j.verdict; Emit "$t.base" $b; Emit "$t.other" $o
  foreach ($m in $metrics) {
    $mk = $m.Replace(" ", "")
    foreach ($arm in $b, $o) {
      $v = @($j.rows | Sort-Object seed | ForEach-Object { [double]$_.$arm.$m })
      Emit "$t.$arm.$mk.mean" (Mean $v); Emit "$t.$arm.$mk.sd" (Sd $v)
      for ($i = 0; $i -lt $v.Count; $i++) { Emit "$t.$arm.$mk.seed$($i+1)" $v[$i] }
    }
    $w = $j."wins_$($o)_$($b)_ties".$m; Emit "$t.wins.$mk" "$($w[0])/$($w[1])/$($w[2])"
    $pd = $j."paired_$($o)_minus_$($b)".$m
    Emit "$t.diff.$mk.mean" $pd.mean; Emit "$t.diff.$mk.lo" $pd.ci95_low; Emit "$t.diff.$mk.hi" $pd.ci95_high; Emit "$t.diff.$mk.p" $pd.p_t
  }
}

# ---- per-run cost, resume, prediction direction
$runs = @(
  @{ tag = "s2"; dir = "stare_input_representation_v1\judged"; arms = "hyper","reified" },
  @{ tag = "s3"; dir = "stare_native_encoder_v1\judged"; arms = "native_hyper","native_reified","native_prune" },
  @{ tag = "j3"; dir = "hahe_same_harness_v1\judged"; arms = ,"hahe" }
)
foreach ($x in $runs) {
  foreach ($arm in $x.arms) {
    $ep = @(); $vr = @(); $obj = @(); $sub = @(); $own = @(); $cp = @()
    foreach ($s in 1..5) {
      $d = Join-Path $Root "$($x.dir)\$arm\seed_$s"; $sm = J "$d\summary.json"; $rc = J "$d\run_config.json"
      $ep += [double]$sm.mean_epoch_time_s; $vr += [double]$sm.peak_vram_mb
      foreach ($line in [System.IO.File]::ReadAllLines("$d\metrics.jsonl")) {
        if (-not $line.Trim()) { continue }; $row = $line | ConvertFrom-Json
        if ($null -ne $row.epoch_time_s) { $sl = if ($null -ne $row.sleep_s) { [double]$row.sleep_s } else { 0.0 }; $cp += [double]$row.epoch_time_s - $sl }
      }
      if ($sm.resumed -or $rc.resumed) { Emit "$($x.tag).$arm.seed$s.resumed_from" "$($rc.resumed_from_epoch) (summary.resumed=$($sm.resumed))" }
      $obj += [double]$sm.last_eval.object_prediction.mrr; $sub += [double]$sm.last_eval.subject_prediction.mrr
      if ($sm.last_eval.hahe_native_ht) { $own += [double]$sm.last_eval.hahe_native_ht.mrr }
      Emit "$($x.tag).$arm.seed$s.object_mrr" $obj[-1]; Emit "$($x.tag).$arm.seed$s.subject_mrr" $sub[-1]
      if ($own.Count -eq $s) { Emit "$($x.tag).$arm.seed$s.own_rule_mrr" $own[-1] }
    }
    Emit "$($x.tag).$arm.epoch_time_s" (Mean $ep); Emit "$($x.tag).$arm.peak_vram_mb" (Mean $vr)
    Emit "$($x.tag).$arm.compute_s_per_epoch" (Mean $cp); Emit "$($x.tag).$arm.compute_rows" $cp.Count
    Emit "$($x.tag).$arm.object_mrr" (Mean $obj); Emit "$($x.tag).$arm.subject_mrr" (Mean $sub)
    if ($own.Count) { Emit "$($x.tag).$arm.own_rule_mrr" (Mean $own) }
  }
}

# ---- learning curves: seed-mean test MRR at each evaluation epoch
function Curve($dir, $arm) {
  $per = @{}
  foreach ($s in 1..5) {
    foreach ($line in [System.IO.File]::ReadAllLines((Join-Path $Root "$dir\$arm\seed_$s\metrics.jsonl"))) {
      if (-not $line.Trim()) { continue }
      $r = $line | ConvertFrom-Json
      if ($r.eval) { if (-not $per.ContainsKey([int]$r.epoch)) { $per[[int]$r.epoch] = @() }; $per[[int]$r.epoch] += [double]$r.eval.metrics.mrr }
    }
  }
  # Hashtable, not [ordered]: an OrderedDictionary treats an int index as a position.
  $out = @{}; foreach ($e in $per.Keys) { if ($per[$e].Count -eq 5) { $out[[int]$e] = Mean $per[$e] } }; $out
}
$c2h = Curve "stare_input_representation_v1\judged" "hyper"; $c2r = Curve "stare_input_representation_v1\judged" "reified"
foreach ($e in ($c2h.Keys | Sort-Object)) { if ($e -le 200) { Emit "curve.s2.reified_minus_native.e$e" ($c2r[$e] - $c2h[$e]) } }
$c3h = Curve "stare_native_encoder_v1\judged" "native_hyper"; $c3r = Curve "stare_native_encoder_v1\judged" "native_reified"; $c3p = Curve "stare_native_encoder_v1\judged" "native_prune"
foreach ($e in ($c3h.Keys | Sort-Object)) { if ($e -le 200) { Emit "curve.s3.reified_minus_hyper.e$e" ($c3r[$e] - $c3h[$e]); Emit "curve.s3.prune_minus_hyper.e$e" ($c3p[$e] - $c3h[$e]) } }
foreach ($e in 50, 120, 401) { if ($c3h.ContainsKey($e)) { Emit "curve.s3.hyper.e$e" $c3h[$e]; Emit "curve.s3.prune.e$e" $c3p[$e]; Emit "curve.s3.reified.e$e" $c3r[$e] } }
foreach ($e in 120, 401) { if ($c2h.ContainsKey($e)) { Emit "curve.s2.native.e$e" $c2h[$e]; Emit "curve.s2.reified.e$e" $c2r[$e] } }
$ch = Curve "hahe_same_harness_v1\judged" "hahe"
foreach ($e in ($ch.Keys | Sort-Object)) { if ($e -le 100 -or $e -eq 300) { Emit "curve.j3.hahe.e$e" $ch[$e] } }
$last = ($c3h.Keys | Measure-Object -Maximum).Maximum; Emit "curve.s3.hyper.final_epoch" $last
# per-seed: is native_hyper the best of the three at the final epoch?
$s3 = J (Join-Path $Root "stare_native_encoder_v1\judged\judgment_native_reified_vs_native_hyper.json")
$s3p = J (Join-Path $Root "stare_native_encoder_v1\judged\judgment_native_prune_vs_native_hyper.json")
foreach ($s in 1..5) {
  $h = ($s3.rows | Where-Object seed -eq $s).native_hyper.mrr; $r = ($s3.rows | Where-Object seed -eq $s).native_reified.mrr; $p = ($s3p.rows | Where-Object seed -eq $s).native_prune.mrr
  Emit "s3.best_of_three.seed$s" ($h -gt $r -and $h -gt $p)
}

# ---- Study 1 diagnostic probe (Figure strengths)
$sp = J (Join-Path $Root "hnn_ontology_representation_split\summary.json")
foreach ($a in $sp.arms) { foreach ($k in "retrieval_hit@5","encoder_acc@1","memory_acc@1") { Emit "probe.$a.$k" $sp.means.$a.$k } }
