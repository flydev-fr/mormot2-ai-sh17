# mormot2-ai PR #6 (e70df09 + sg32.patch) / main cf77872 / llama.cpp b12977, Vulkan
# Same protocol as the run-bench.ps1 of the v0.1.0 bench, whose helper functions are reused as is
# (process start, no power throttling, parsers, VRAM sampling). Needs that folder set up, the
# PR #6 build of the e70df09 bench (src\main-sg32), and src\main built here at cf77872.
param([int]$Runs = 5, [int]$SwitchRuns = 3, [int]$VramRuns = 3, [int]$VramSampleMs = 50,
  [string]$GpuMatch = 'Radeon RX 9060 XT')
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# the v0.1.0 bench: the parent folder in the shared branch, else a sibling folder
$Old = Split-Path $PSScriptRoot
if (-not (Test-Path "$Old\run-bench.ps1")) { $Old = Join-Path $Old 'bench-mormot2-ai-v0.1.0' }
$ResDir = Join-Path $PSScriptRoot 'results'
$RawDir = Join-Path $ResDir 'raw'
New-Item -ItemType Directory -Force $RawDir | Out-Null
$ast = [System.Management.Automation.Language.Parser]::ParseFile("$Old\run-bench.ps1", [ref]$null, [ref]$null)
$want = 'Get-AdapterDedicated', 'Invoke-Run', 'Read-Native', 'Read-Llama', 'Assert-Gpu', 'Get-Median'
foreach ($f in $ast.FindAll({ $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $false)) {
  if ($f.Name -in $want) { . ([scriptblock]::Create($f.Extent.Text)) }
}
$cs = $ast.FindAll({ $args[0] -is [System.Management.Automation.Language.StringConstantExpressionAst] -and $args[0].Value -match 'class BenchQos' }, $true) | Select-Object -First 1
Add-Type -TypeDefinition $cs.Value

$Model = "$Old\models\Qwen3-0.6B-Q8_0.gguf"
$LlamaBench = (Get-ChildItem "$Old\tools\llama-b12977-vulkan" -Recurse -Filter llama-bench.exe | Select-Object -First 1).FullName
$Pr6 = Join-Path (Split-Path $PSScriptRoot) 'main-e70df09\src\main-sg32\bin\delphi\demos\llm-bench.exe'
if (-not (Test-Path $Pr6)) { $Pr6 = Join-Path (Split-Path $PSScriptRoot) 'bench-mormot2-ai-main-e70df09\src\main-sg32\bin\delphi\demos\llm-bench.exe' }
$Native = [ordered]@{
  'PR6-e70df09'  = $Pr6
  'main-cf77872' = "$PSScriptRoot\src\main\bin\delphi\demos\llm-bench.exe"
}
foreach ($e in $Native.Values) { if (-not (Test-Path $e)) { throw "missing $e" } }
$lc = @('-m', $Model, '-ngl', '99', '-fa', 'on', '-b', '2048', '-ub', '512', '-ctk', 'f16', '-ctv', 'f16', '-r', '1', '-o', 'jsonl')

# prompt, new tokens, scenarios taken from a native run
$Shapes = @(
  @{ P = 512; N = 128; Pp = 'pp512'; Tg = 'tg128@d512' }
  @{ P = 1; N = 128; Pp = $null; Tg = 'tg128@d0' }
  @{ P = 1024; N = 8; Pp = 'pp1024'; Tg = $null }
  @{ P = 2048; N = 8; Pp = 'pp2048'; Tg = $null }
  @{ P = 4096; N = 8; Pp = 'pp4096'; Tg = $null }
)
$Commands = foreach ($s in $Shapes) {
  foreach ($e in $Native.Keys) {
    @{ Key = "$e-$($s.P)-$($s.N)"; Engine = $e; Exe = $Native[$e]; Args = @($Model, "$($s.P)", "$($s.N)", 'vulkan'); Shape = $s }
  }
  if ($s.Pp) { @{ Key = "llama-$($s.Pp)"; Engine = 'llama.cpp'; Exe = $LlamaBench; Args = $lc + @('-p', "$($s.P)", '-n', '0'); Scenario = $s.Pp } }
  if ($s.Tg) {
    $d = if ($s.P -eq 1) { '0' } else { "$($s.P)" }
    @{ Key = "llama-tg128-d$d"; Engine = 'llama.cpp'; Exe = $LlamaBench; Args = $lc + @('-p', '0', '-n', '128', '-d', $d); Scenario = $s.Tg }
  }
}

function Get-CmpRows($c, $r, [string]$phase, [int]$run) {
  if ($c.Engine -eq 'llama.cpp') {
    foreach ($j in Read-Llama $r.Out) {
      Assert-Gpu $j.gpu_info 'llama.cpp'
      if ($j.n_gpu_layers -lt 29) { throw "n_gpu_layers $($j.n_gpu_layers)" }
      [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $c.Engine; Scenario = $c.Scenario; TokensPerSec = [double]$j.avg_ts; Hash = '' }
    }
    return
  }
  $n = Read-Native $r.Out
  Assert-Gpu $n.Device $c.Engine
  if ($n.PrefillTokens -ne $c.Shape.P -or $n.DecodeTokens -ne $c.Shape.N) { throw "$($c.Key): $($n.PrefillTokens) / $($n.DecodeTokens) tokens" }
  $h = [regex]::Match((Get-Content -Raw $r.Out), 'tokens hash ([^\r\n]+)').Groups[1].Value
  if ($c.Shape.Pp) { [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $c.Engine; Scenario = $c.Shape.Pp; TokensPerSec = $n.PrefillTps; Hash = $h } }
  if ($c.Shape.Tg) { [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $c.Engine; Scenario = $c.Shape.Tg; TokensPerSec = $n.DecodeTps; Hash = $h } }
}

function Get-Summary($rows) {
  $rows | Group-Object Engine, Scenario | ForEach-Object {
    $v = [double[]]@($_.Group | ForEach-Object TokensPerSec)
    $m = $v | Measure-Object -Minimum -Maximum
    [pscustomobject]@{ Scenario = $_.Group[0].Scenario; Engine = $_.Group[0].Engine; Runs = $v.Count
      Median = [math]::Round((Get-Median $v), 1); Min = [math]::Round($m.Minimum, 1); Max = [math]::Round($m.Maximum, 1)
      Hashes = @($_.Group.Hash | Sort-Object -Unique) -join ' ; ' }
  } | Sort-Object Scenario, Engine
}

Get-ChildItem Env: | Where-Object Name -like 'LAI_*' | ForEach-Object { throw "unset $($_.Name) first" }
$all = @(foreach ($c in $Commands) { Get-CmpRows $c (Invoke-Run $c.Exe $c.Args "warmup-$($c.Key)") 'warmup' 0 })
for ($i = 1; $i -le $Runs; $i++) {
  Write-Host "measured pass $i / $Runs"
  # the starting command moves on every pass, so no engine always follows the same one
  $o = (($i - 1) * 3) % $Commands.Count
  foreach ($c in @($Commands[$o..($Commands.Count - 1)]) + @(if ($o) { $Commands[0..($o - 1)] })) {
    $all += @(Get-CmpRows $c (Invoke-Run $c.Exe $c.Args "run$i-$($c.Key)") 'measured' $i)
  }
}
$all | Export-Csv "$ResDir\runs.csv" -NoTypeInformation -Encoding utf8
$sum = Get-Summary ($all | Where-Object Phase -eq 'measured')
$sum | Export-Csv "$ResDir\summary.csv" -NoTypeInformation -Encoding utf8
$sum | Format-Table Scenario, Engine, Runs, Median, Min, Max -AutoSize | Out-String -Width 160 | Write-Host

# Sven's switches, on main cf77872 only; 512 prompt tokens with 128 new ones, so decode at depth 512 too
$sw = [ordered]@{
  'default' = @{}; 'VULKAN_COOPMAT=0' = @{ LAI_VULKAN_COOPMAT = '0' }; 'COOPMAT=0' = @{ LAI_COOPMAT = '0' }; 'FLASH_CM=0' = @{ LAI_FLASH_CM = '0' }
  'CM_SPLIT_GROUPS=0' = @{ LAI_CM_SPLIT_GROUPS = '0' }; 'CM_SPLIT_GROUPS=64' = @{ LAI_CM_SPLIT_GROUPS = '64' }
  'CM_SPLIT_GROUPS=128' = @{ LAI_CM_SPLIT_GROUPS = '128' }; 'CM_SPLIT_GROUPS=512' = @{ LAI_CM_SPLIT_GROUPS = '512' }
  'FOLD_SUMS=0' = @{ LAI_FOLD_SUMS = '0' }; 'CM_HALF=0' = @{ LAI_CM_HALF = '0' }; 'CHUNK_ROWS=512' = @{ LAI_CHUNK_ROWS = '512' }
}
$srows = @()
for ($i = 1; $i -le $SwitchRuns; $i++) {
  foreach ($p in 512, 2048) {
    $nn = if ($p -eq 512) { 128 } else { 8 }
    foreach ($k in $sw.Keys) {
      $c = @{ Key = "sw-$k-$p"; Engine = $k; Shape = @{ P = $p; N = $nn; Pp = "pp$p"; Tg = $(if ($nn -eq 128) { 'tg128@d512' } else { $null }) } }
      $srows += @(Get-CmpRows $c (Invoke-Run $Native['main-cf77872'] @($Model, "$p", "$nn", 'vulkan') "switch$i-$($k -replace '=','_')-$p" $sw[$k]) 'switch' $i)
    }
  }
}
$ssum = Get-Summary $srows
$ssum | Export-Csv "$ResDir\switches.csv" -NoTypeInformation -Encoding utf8
$ssum | Format-Table Scenario, Engine, Runs, Median, Min, Max -AutoSize | Out-String -Width 160 | Write-Host

$vram = for ($i = 1; $i -le $VramRuns; $i++) {
  foreach ($c in $Commands | Where-Object { $_.Key -match '-512-128$|llama-pp512$|llama-tg128-d512$' }) {
    $r = Invoke-Run $c.Exe $c.Args "vram$i-$($c.Key)" -SampleVram
    [pscustomobject]@{ Run = $i; Command = $c.Key; ProcessPeakMiB = [math]::Round($r.VramProcPeak / 1MB, 1); BoardDeltaMiB = [math]::Round(($r.VramBoardPeak - $r.VramBoardIdle) / 1MB, 1) }
  }
}
$vram | Export-Csv "$ResDir\vram.csv" -NoTypeInformation -Encoding utf8
$vram | Group-Object Command | ForEach-Object { $m = $_.Group | Measure-Object ProcessPeakMiB -Minimum -Maximum; '{0,-22} VRAM process {1}-{2} MiB' -f $_.Name, $m.Minimum, $m.Maximum }
"token hashes (native):"
$all | Where-Object { $_.Phase -eq 'measured' -and $_.Hash } | Group-Object Scenario | ForEach-Object { $_.Name; $_.Group | Group-Object Engine | ForEach-Object { "  $($_.Name): $(@($_.Group.Hash | Sort-Object -Unique) -join ' ; ')" } }
