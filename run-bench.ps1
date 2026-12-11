<#
.SYNOPSIS
  Reproducible Vulkan benchmark: mormot2-ai v0.1.0 (demos/infer/llm-bench, mode
  "vulkan") against llama.cpp b12977 (= tag v1.1.1, llama-bench, Vulkan build),
  on the same Qwen3-0.6B Q8_0 GGUF file.

.DESCRIPTION
  1. Setup (skipped with -SkipSetup): clones mormot2-ai at v0.1.0, fetches the
     mORMot2 commit that v0.1.0 pins in UPSTREAM_BASE, downloads mORMot2's
     static objects (2.4-stable release), builds llm-bench and llm-quickstart
     with the tag's own scripts\build-delphi-demos.ps1 (Delphi 13, Win64),
     downloads the official llama.cpp b12977 Windows Vulkan x64 build and the
     GGUF at a pinned Hugging Face revision. Every download is checked against
     its SHA-256; every clone against its commit.
  2. Environment: GPU, driver, Vulkan summary, CPU, OS, compiler, versions.
  3. Evidence: short text generation on both engines, one llama-bench run in
     verbose mode per scenario (device, offloaded layers, KV cache placement),
     one llm-bench run with LAI_VULKAN_PROFILE=1 (per-shader GPU times).
  4. Throughput: one warm-up pass of every command (discarded), then -Runs
     passes, engines alternating, never in parallel. One process per run; the
     model load is outside every timed section (both tools time only the
     compute). Each child process is opted out of Windows power throttling
     (EcoQoS), as llm-bench does for itself.
  5. VRAM: -VramRuns extra runs of every command (peak = max over them),
     sampled every -VramSampleMs ms with
     the Windows counters "GPU Process Memory\Dedicated Usage" (this process
     only) and "GPU Adapter Memory\Dedicated Usage" (whole board, all apps).
     Not part of the throughput runs.

  Scenarios (same on both engines):
    pp512       512 prompt tokens in one batch, empty context, logits of the last row
    tg128@d512  128 tokens decoded one by one after a 512-token context (untimed fill)
    tg128@d0    128 tokens decoded one by one on an (almost) empty context
                (llm-bench needs at least 1 prompt token: depth 1 there, 0 in llama-bench)

  For another GPU (e.g. Intel Arc B580):  .\run-bench.ps1 -GpuMatch 'Arc'

.NOTES
  Requires: git, curl.exe, tar.exe (Windows 10+), Delphi 13 (dcc64 37.0) for
  the build step, a Vulkan driver. Nothing is installed or changed system-wide.
#>
[CmdletBinding()]
param(
  [string]$Root = $PSScriptRoot,
  # substring the selected device name must contain, on both engines
  [string]$GpuMatch = 'Radeon RX 9060 XT',
  [int]$Runs = 5,
  [int]$VramSampleMs = 50,
  [int]$VramRuns = 3,
  [switch]$SkipSetup,
  # dcc64.exe to pass to build-delphi-demos.ps1 (-Dcc); empty = its default (Delphi 13)
  [string]$Dcc = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2

# ---------------------------------------------------------------- pinned inputs
$Pin = [ordered]@{
  Mormot2AiRepo    = 'https://github.com/landrix/mormot2-ai.git'
  Mormot2AiTag     = 'v0.1.0'
  Mormot2AiCommit  = '8515e8c5d2a075cd3de4c76a798a3ee880a6cb65'
  Mormot2Repo      = 'https://github.com/synopse/mORMot2.git'
  Mormot2Commit    = '3a4443f95bf880537f9420d93ae471f14b487c7f' # UPSTREAM_BASE of v0.1.0
  StaticUrl        = 'https://github.com/synopse/mORMot2/releases/download/2.4-stable/mormot2static.7z'
  StaticSha256     = '217abb09cc0bbc32a6deb172f2f7bc423ae723f390d7f9c665bbb0e339502b5b'
  LlamaBuild       = 'b12977'
  LlamaCommit      = '1579b02545274244eb159d204218d8dfab37baf0' # = tag v1.1.1
  LlamaUrl         = 'https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-vulkan-x64.zip'
  LlamaSha256      = '7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f'
  ModelRevision    = '23749fefcc72300e3a2ad315e1317431b06b590a'
  ModelUrl         = 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf'
  ModelSha256      = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
}

$Root = (Resolve-Path $Root).Path
$SrcDir = Join-Path $Root 'src'
$LaiDir = Join-Path $SrcDir 'mormot2-ai'
$M2Dir = Join-Path $SrcDir 'mORMot2'
$DlDir = Join-Path $Root 'downloads'
$LlamaDir = Join-Path $Root "tools\llama-$($Pin.LlamaBuild)-vulkan"
$Model = Join-Path $Root 'models\Qwen3-0.6B-Q8_0.gguf'
$BinDir = Join-Path $LaiDir 'bin\delphi\demos'
$LlmBench = Join-Path $BinDir 'llm-bench.exe'
$Quickstart = Join-Path $BinDir 'llm-quickstart.exe'
$LlamaBench = Join-Path $LlamaDir 'llama-bench.exe'
$LlamaCompletion = Join-Path $LlamaDir 'llama-completion.exe'
$LogDir = Join-Path $Root 'logs'
$RawDir = Join-Path $Root 'results\raw'
$ResDir = Join-Path $Root 'results'
foreach ($d in $SrcDir, $DlDir, (Split-Path $Model), $LogDir, $RawDir, (Join-Path $LogDir 'evidence')) {
  New-Item -ItemType Directory -Force -Path $d | Out-Null
}

function Write-Step([string]$m) { Write-Host "== $m" -ForegroundColor Cyan }

function Get-Sha256([string]$path) { (Get-FileHash -Algorithm SHA256 $path).Hash.ToLowerInvariant() }

function Assert-Sha256([string]$path, [string]$expected) {
  $h = Get-Sha256 $path
  if ($h -ne $expected) { throw "SHA-256 mismatch for $path : $h, expected $expected" }
}

function Get-Download([string]$url, [string]$path, [string]$sha) {
  if (-not (Test-Path $path)) {
    Write-Host "download $url"
    & curl.exe -sSfL -o $path $url
    if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE): $url" }
  }
  Assert-Sha256 $path $sha
}

function Assert-Commit([string]$repo, [string]$commit) {
  $head = (& git -C $repo rev-parse HEAD).Trim()
  if ($head -ne $commit) { throw "$repo is at $head, expected $commit" }
}

# ---------------------------------------------------------------- 1. setup
if (-not $SkipSetup) {
  Write-Step 'setup: sources'
  if (-not (Test-Path (Join-Path $LaiDir '.git'))) {
    & git clone --quiet $Pin.Mormot2AiRepo $LaiDir
    & git -C $LaiDir checkout --quiet $Pin.Mormot2AiTag
  }
  Assert-Commit $LaiDir $Pin.Mormot2AiCommit
  if (-not (Test-Path (Join-Path $M2Dir '.git'))) {
    & git init --quiet $M2Dir
    & git -C $M2Dir remote add origin $Pin.Mormot2Repo
    & git -C $M2Dir fetch --quiet --depth 1 origin $Pin.Mormot2Commit
    & git -C $M2Dir checkout --quiet FETCH_HEAD
  }
  Assert-Commit $M2Dir $Pin.Mormot2Commit

  Write-Step 'setup: mORMot2 static objects (Delphi)'
  $staticArchive = Join-Path $DlDir 'mormot2static.7z'
  Get-Download $Pin.StaticUrl $staticArchive $Pin.StaticSha256
  if (-not (Test-Path (Join-Path $M2Dir 'static\delphi\crc32c64.obj'))) {
    New-Item -ItemType Directory -Force (Join-Path $M2Dir 'static') | Out-Null
    & tar.exe -xf $staticArchive -C (Join-Path $M2Dir 'static') delphi
  }

  Write-Step 'setup: build llm-bench and llm-quickstart (tag script, Delphi Win64)'
  $env:MORMOT2_ROOT = $M2Dir
  $buildScript = Join-Path $LaiDir 'scripts\build-delphi-demos.ps1'
  foreach ($demo in 'infer\llm-bench.lpr', 'llm\llm-quickstart.lpr') {
    $name = [IO.Path]::GetFileNameWithoutExtension($demo)
    $buildArgs = @{ Demo = $demo }
    if ($Dcc) { $buildArgs.Dcc = $Dcc }
    & $buildScript @buildArgs *>&1 | Tee-Object (Join-Path $LogDir "build-$name-delphi.log")
    if ($LASTEXITCODE -ne 0) { throw "build of $demo failed, see logs\build-$name-delphi.log" }
  }

  Write-Step "setup: llama.cpp $($Pin.LlamaBuild) Vulkan x64"
  $llamaZip = Join-Path $DlDir "llama-$($Pin.LlamaBuild)-bin-win-vulkan-x64.zip"
  Get-Download $Pin.LlamaUrl $llamaZip $Pin.LlamaSha256
  if (-not (Test-Path $LlamaBench)) {
    New-Item -ItemType Directory -Force $LlamaDir | Out-Null
    & tar.exe -xf $llamaZip -C $LlamaDir
  }

  Write-Step 'setup: model'
  Get-Download $Pin.ModelUrl $Model $Pin.ModelSha256
}
foreach ($f in $LlmBench, $Quickstart, $LlamaBench, $LlamaCompletion, $Model) {
  if (-not (Test-Path $f)) { throw "missing: $f (run without -SkipSetup)" }
}
Write-Step 'model hash'
$modelSha = Get-Sha256 $Model
if ($modelSha -ne $Pin.ModelSha256) { throw "model hash $modelSha, expected $($Pin.ModelSha256)" }
Write-Host "Qwen3-0.6B-Q8_0.gguf sha256 $modelSha"

# no tuning variable of llm-bench may leak into the runs
Get-ChildItem Env: | Where-Object Name -like 'LAI_*' | ForEach-Object { Remove-Item "Env:$($_.Name)" }

# ---------------------------------------------------------------- helpers: process, power, VRAM
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class BenchQos {
  [StructLayout(LayoutKind.Sequential)]
  public struct PowerThrottling { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll", SetLastError = true)]
  static extern bool SetProcessInformation(IntPtr hProcess, int infoClass, ref PowerThrottling info, uint size);
  // PROCESS_POWER_THROTTLING_EXECUTION_SPEED switched off for this process only
  public static bool NoPowerThrottling(IntPtr hProcess) {
    PowerThrottling s = new PowerThrottling();
    s.Version = 1; s.ControlMask = 1; s.StateMask = 0;
    return SetProcessInformation(hProcess, 4 /* ProcessPowerThrottling */, ref s,
      (uint)Marshal.SizeOf(typeof(PowerThrottling)));
  }
}
'@

function Get-AdapterDedicated {
  # bytes of dedicated memory in use per adapter LUID, all processes
  $r = @{}
  $cat = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Adapter Memory'
  foreach ($i in $cat.GetInstanceNames()) {
    $c = New-Object System.Diagnostics.PerformanceCounter 'GPU Adapter Memory', 'Dedicated Usage', $i, $true
    $r[$i] = $c.RawValue
    $c.Dispose()
  }
  $r
}

# runs one command; returns @{ExitCode; Out; Err; VramProcPeak; VramBoardPeak; VramBoardIdle; Luid}
function Invoke-Run([string]$exe, [string[]]$argv, [string]$tag, [hashtable]$envVars = @{}, [switch]$SampleVram) {
  $out = Join-Path $RawDir "$tag.out.txt"
  $err = Join-Path $RawDir "$tag.err.txt"
  $saved = @{}
  foreach ($k in $envVars.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envVars[$k]) }
  $idle = $null
  if ($SampleVram) { $idle = Get-AdapterDedicated }
  try {
    $quoted = $argv | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $p = Start-Process -FilePath $exe -ArgumentList $quoted -NoNewWindow -PassThru `
      -RedirectStandardOutput $out -RedirectStandardError $err
  } finally {
    foreach ($k in $envVars.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
  $null = $p.Handle # keeps the handle, so ExitCode is readable after the exit
  $qos = [BenchQos]::NoPowerThrottling($p.Handle)
  $procPeak = [int64]0; $boardPeak = @{}; $perLuid = @{}
  if ($SampleVram) {
    $prefix = "pid_$($p.Id)_"
    $procCat = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Process Memory'
    $adCat = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Adapter Memory'
    $procCounters = @{}; $adCounters = @{}
    foreach ($i in $adCat.GetInstanceNames()) {
      $adCounters[$i] = New-Object System.Diagnostics.PerformanceCounter 'GPU Adapter Memory', 'Dedicated Usage', $i, $true
      $boardPeak[$i] = [int64]0
    }
    while (-not $p.HasExited) {
      foreach ($i in $procCat.GetInstanceNames()) {
        if ($i.StartsWith($prefix) -and -not $procCounters.ContainsKey($i)) {
          $procCounters[$i] = New-Object System.Diagnostics.PerformanceCounter 'GPU Process Memory', 'Dedicated Usage', $i, $true
        }
      }
      $sum = [int64]0
      foreach ($i in @($procCounters.Keys)) {
        try { $v = $procCounters[$i].RawValue } catch { $v = 0 }
        $sum += $v
        $luid = $i.Substring($prefix.Length)
        if (-not $perLuid.ContainsKey($luid) -or $perLuid[$luid] -lt $v) { $perLuid[$luid] = $v }
      }
      if ($sum -gt $procPeak) { $procPeak = $sum }
      foreach ($i in @($adCounters.Keys)) {
        $v = $adCounters[$i].RawValue
        if ($v -gt $boardPeak[$i]) { $boardPeak[$i] = $v }
      }
      Start-Sleep -Milliseconds $VramSampleMs
    }
    foreach ($c in @($procCounters.Values) + @($adCounters.Values)) { $c.Dispose() }
  }
  $p.WaitForExit()
  $res = @{ ExitCode = $p.ExitCode; Out = $out; Err = $err; Qos = $qos }
  if ($SampleVram) {
    # the board is the adapter on which this process held the most dedicated memory
    $luid = ($perLuid.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 1).Key
    $res.Luid = $luid
    $res.VramProcPeak = $procPeak
    $res.VramBoardPeak = if ($luid) { $boardPeak[$luid] } else { $null }
    $res.VramBoardIdle = if ($luid) { $idle[$luid] } else { $null }
  }
  if ($p.ExitCode -ne 0) { throw "$tag : exit code $($p.ExitCode), see $out / $err" }
  $res
}

# llm-bench output -> device, prefill/decode counts and rates
function Read-Native([string]$path) {
  $t = Get-Content -Raw $path
  $r = [ordered]@{}
  if ($t -match 'vulkan: (.+?) \(type (\d+)\), weights uploaded in (\d+) ms') { $r.Device = $Matches[1]; $r.DeviceType = [int]$Matches[2]; $r.UploadMs = [int]$Matches[3] }
  if ($t -match 'prefill: (\d+) tokens in (\d+) ms = ([\d.]+) tokens/s') { $r.PrefillTokens = [int]$Matches[1]; $r.PrefillTps = [double]$Matches[3] }
  if ($t -match 'decode: (\d+) tokens in (\d+) ms = ([\d.]+) tokens/s') { $r.DecodeTokens = [int]$Matches[1]; $r.DecodeTps = [double]$Matches[3] }
  if ($t -match 'context: (\d+) tokens') { $r.ContextTokens = [int]$Matches[1] }
  if ($t -match 'KV cache in half floats: (\d)') { $r.KvF16 = $Matches[1] -eq '1' }
  [pscustomobject]$r
}

# llama-bench -o jsonl output -> one object per test
function Read-Llama([string]$path) {
  Get-Content $path | Where-Object { $_.StartsWith('{') } | ForEach-Object { $_ | ConvertFrom-Json }
}

function Assert-Gpu([string]$name, [string]$engine) {
  if ($name -notlike "*$GpuMatch*") { throw "$engine selected '$name', which does not match -GpuMatch '$GpuMatch'" }
}

# ---------------------------------------------------------------- commands
$llamaCommon = @('-m', $Model, '-ngl', '99', '-fa', 'on', '-b', '2048', '-ub', '512',
  '-ctk', 'f16', '-ctv', 'f16', '-r', '1', '-o', 'jsonl')
$Commands = @(
  @{ Key = 'native-512-128'; Engine = 'mormot2-ai'; Exe = $LlmBench; Args = @($Model, '512', '128', 'vulkan') }
  @{ Key = 'llama-pp512'; Engine = 'llama.cpp'; Exe = $LlamaBench; Args = $llamaCommon + @('-p', '512', '-n', '0') }
  @{ Key = 'llama-tg128-d512'; Engine = 'llama.cpp'; Exe = $LlamaBench; Args = $llamaCommon + @('-p', '0', '-n', '128', '-d', '512') }
  @{ Key = 'native-1-128'; Engine = 'mormot2-ai'; Exe = $LlmBench; Args = @($Model, '1', '128', 'vulkan') }
  @{ Key = 'llama-tg128-d0'; Engine = 'llama.cpp'; Exe = $LlamaBench; Args = $llamaCommon + @('-p', '0', '-n', '128', '-d', '0') }
)

# one run -> rows of runs.csv
function Get-Rows([hashtable]$cmd, $res, [string]$phase, [int]$run) {
  $rows = @()
  if ($cmd.Engine -eq 'mormot2-ai') {
    $n = Read-Native $res.Out
    Assert-Gpu $n.Device 'mormot2-ai'
    if ($cmd.Key -eq 'native-512-128') {
      if ($n.PrefillTokens -ne 512) { throw "native prefill counted $($n.PrefillTokens) tokens" }
      $rows += [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $cmd.Engine; Scenario = 'pp512'; Tokens = $n.PrefillTokens; TokensPerSec = $n.PrefillTps; Device = $n.Device; Source = $res.Out }
      $sc = 'tg128@d512'
    } else { $sc = 'tg128@d0' }
    if ($n.DecodeTokens -ne 128) { throw "native decode produced $($n.DecodeTokens) tokens" }
    $rows += [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $cmd.Engine; Scenario = $sc; Tokens = $n.DecodeTokens; TokensPerSec = $n.DecodeTps; Device = $n.Device; Source = $res.Out }
  } else {
    foreach ($j in Read-Llama $res.Out) {
      Assert-Gpu $j.gpu_info 'llama.cpp'
      if ($j.n_gpu_layers -lt 29) { throw "llama.cpp n_gpu_layers $($j.n_gpu_layers)" }
      if ($j.n_prompt -gt 0) { $sc = "pp$($j.n_prompt)"; $tok = $j.n_prompt }
      else { $sc = "tg$($j.n_gen)@d$($j.n_depth)"; $tok = $j.n_gen }
      if ($tok -ne 512 -and $tok -ne 128) { throw "llama.cpp test with $tok tokens" }
      $rows += [pscustomobject]@{ Phase = $phase; Run = $run; Engine = $cmd.Engine; Scenario = $sc; Tokens = $tok; TokensPerSec = [double]$j.avg_ts; Device = $j.gpu_info; Source = $res.Out }
    }
  }
  $rows
}

# ---------------------------------------------------------------- 2. environment
Write-Step 'environment'
$gpu = Get-CimInstance Win32_VideoController | Where-Object Name -like "*$GpuMatch*" | Select-Object -First 1
if (-not $gpu) { throw "no video controller matches '$GpuMatch'" }
& vulkaninfo --summary *> (Join-Path $LogDir 'vulkaninfo-summary.txt')
$dccExe = if ($Dcc) { $Dcc } else { Join-Path ${env:ProgramFiles(x86)} 'Embarcadero\Studio\37.0\bin\dcc64.exe' }
$envInfo = [ordered]@{
  Date            = (Get-Date).ToString('s')
  OS              = (Get-CimInstance Win32_OperatingSystem | ForEach-Object { "$($_.Caption) $($_.Version)" })
  CPU             = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
  GPU             = $gpu.Name
  GpuDriver       = $gpu.DriverVersion
  GpuDriverDate   = $gpu.DriverDate.ToString('yyyy-MM-dd')
  VulkanSummary   = 'logs/vulkaninfo-summary.txt'
  Mormot2AiCommit = (& git -C $LaiDir rev-parse HEAD).Trim()
  Mormot2Commit   = (& git -C $M2Dir rev-parse HEAD).Trim()
  Delphi          = ((& $dccExe --version 2>&1) | Select-Object -First 1 | Out-String).Trim()
  LlamaVersion    = ((& $LlamaBench --version 2>&1) | Where-Object { $_ -match '^(version|built with)' }) -join '; '
  ModelSha256     = $modelSha
  Pins            = $Pin
}
$envInfo | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $ResDir 'environment.json') -Encoding utf8
$envInfo.GetEnumerator() | Where-Object Key -ne 'Pins' | ForEach-Object { '{0,-16} {1}' -f $_.Key, $_.Value }

# ---------------------------------------------------------------- 3. evidence
Write-Step 'evidence: short text generation'
$q = 'Why is the sky blue? Answer in two sentences.'
& $Quickstart $Model $q vulkan *> (Join-Path $LogDir 'evidence\mormot2ai-quickstart-vulkan.txt')
if ($LASTEXITCODE -ne 0) { throw 'llm-quickstart failed' }
Get-Content (Join-Path $LogDir 'evidence\mormot2ai-quickstart-vulkan.txt')
& $LlamaCompletion -m $Model -ngl 99 -fa on -cnv -st --jinja --temp 0 -n 96 -p $q *> (Join-Path $LogDir 'evidence\llamacpp-completion-vulkan.txt')
if ($LASTEXITCODE -ne 0) { throw 'llama-completion failed' }

Write-Step 'evidence: device, offload and KV placement (llama-bench -v) / GPU shader profile (llm-bench)'
foreach ($c in $Commands | Where-Object Engine -eq 'llama.cpp') {
  $log = Join-Path $LogDir "evidence\$($c.Key)-verbose.txt"
  & $c.Exe ($c.Args + @('-v')) *> $log
  if ($LASTEXITCODE -ne 0) { throw "$($c.Key) -v failed" }
  $t = Get-Content -Raw $log
  if ($t -notmatch "using device Vulkan\d+ \(([^)]*)\)") { throw "$($c.Key): no Vulkan device line" }
  Assert-Gpu $Matches[1] 'llama.cpp'
  if ($t -notmatch 'offloaded (\d+)/(\d+) layers to GPU' -or $Matches[1] -ne $Matches[2]) { throw "$($c.Key): not every layer offloaded" }
  Write-Host ("{0}: {1}; {2}" -f $c.Key, ([regex]::Match($t, 'offloaded \d+/\d+ layers to GPU').Value),
    ([regex]::Match($t, 'llama_kv_cache:\s+(\S+) KV buffer size\s+=\s+[\d.]+ MiB').Value))
}
$r = Invoke-Run $LlmBench @($Model, '512', '128', 'vulkan') 'evidence-native-512-128-profile' @{ LAI_VULKAN_PROFILE = '1' }
Copy-Item $r.Out (Join-Path $LogDir 'evidence\native-512-128-profile.txt') -Force
Get-Content $r.Out

# ---------------------------------------------------------------- 4. throughput
$all = @()
Write-Step 'warm-up (discarded)'
foreach ($c in $Commands) {
  $r = Invoke-Run $c.Exe $c.Args "warmup-$($c.Key)"
  $all += Get-Rows $c $r 'warmup' 0
}
for ($i = 1; $i -le $Runs; $i++) {
  Write-Step "measured pass $i / $Runs"
  foreach ($c in $Commands) {
    $r = Invoke-Run $c.Exe $c.Args ("run{0}-{1}" -f $i, $c.Key)
    $rows = Get-Rows $c $r 'measured' $i
    $rows | ForEach-Object { '{0,-11} {1,-11} {2,10:N1} t/s' -f $_.Engine, $_.Scenario, $_.TokensPerSec }
    $all += $rows
  }
}
$all | Export-Csv (Join-Path $ResDir 'runs.csv') -NoTypeInformation -Encoding utf8

function Get-Median([double[]]$v) {
  $s = @($v | Sort-Object)
  $n = $s.Count
  if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 }
}
$summary = $all | Where-Object Phase -eq 'measured' | Group-Object Engine, Scenario | ForEach-Object {
  $v = [double[]]($_.Group | ForEach-Object TokensPerSec)
  [pscustomobject]@{
    Engine = $_.Group[0].Engine; Scenario = $_.Group[0].Scenario; Runs = $v.Count
    Median = [math]::Round((Get-Median $v), 1)
    Min = [math]::Round(($v | Measure-Object -Minimum).Minimum, 1)
    Max = [math]::Round(($v | Measure-Object -Maximum).Maximum, 1)
  }
} | Sort-Object Scenario, Engine
$summary | Export-Csv (Join-Path $ResDir 'summary.csv') -NoTypeInformation -Encoding utf8
$summary | Format-Table -AutoSize | Out-String | Write-Host

# ---------------------------------------------------------------- 5. VRAM
Write-Step "VRAM ($VramRuns separate runs per command, sampled every $VramSampleMs ms)"
$vram = for ($i = 1; $i -le $VramRuns; $i++) {
  foreach ($c in $Commands) {
    $r = Invoke-Run $c.Exe $c.Args ("vram{0}-{1}" -f $i, $c.Key) -SampleVram
    [pscustomobject]@{
      Run = $i; Command = $c.Key; Engine = $c.Engine
      ProcessDedicatedPeakMiB = [math]::Round($r.VramProcPeak / 1MB, 1)
      BoardDedicatedIdleMiB = [math]::Round($r.VramBoardIdle / 1MB, 1)
      BoardDedicatedPeakMiB = [math]::Round($r.VramBoardPeak / 1MB, 1)
      BoardDeltaMiB = [math]::Round(($r.VramBoardPeak - $r.VramBoardIdle) / 1MB, 1)
      AdapterLuid = $r.Luid
    }
  }
}
$vram | Export-Csv (Join-Path $ResDir 'vram.csv') -NoTypeInformation -Encoding utf8
$vramSummary = $vram | Group-Object Command | ForEach-Object {
  $p = $_.Group | Measure-Object ProcessDedicatedPeakMiB -Minimum -Maximum
  $b = $_.Group | Measure-Object BoardDeltaMiB -Minimum -Maximum
  [pscustomobject]@{
    Command = $_.Name; Engine = $_.Group[0].Engine
    ProcessPeakMaxMiB = $p.Maximum; ProcessPeakMinMiB = $p.Minimum
    BoardDeltaMaxMiB = $b.Maximum; BoardDeltaMinMiB = $b.Minimum
  }
}
$vramSummary | Export-Csv (Join-Path $ResDir 'vram-summary.csv') -NoTypeInformation -Encoding utf8
$vramSummary | Format-Table -AutoSize | Out-String | Write-Host
Write-Step "done: results\summary.csv, runs.csv, vram.csv, vram-summary.csv, environment.json, results\raw, logs\evidence"
