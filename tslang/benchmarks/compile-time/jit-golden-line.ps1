# How long golden_line takes to compile under the JIT: cold (cache emptied) and edit-one-file (a comment added to
# golden_line.ts, every module cached). Works on a copy of native_ts_graphics' examples\golden_line, the examples it
# imports from (opacity_micromaps) and core, so
# the edit never touches the real tree. Prints the median of -Runs runs of each, wall seconds and the
# --mlir-timing "MLIR generation" seconds (cheap dry runs design, step 0).
#
#   pwsh jit-golden-line.ps1 -Exe <tslang.exe> [-Runs 3] [-Jobs 16] [-Bin <folder of the interop dlls>]
param(
    [Parameter(Mandatory)][string]$Exe,
    [int]$Runs = 3,
    [int]$Jobs = 16,
    [string]$Source = "I:\native_ts_graphics",
    [string]$Work = "$env:TEMP\tslang-jit-golden-line",
    [string]$Bin = "I:\native_ts_graphics\build-release-own\bin"
)

$ErrorActionPreference = "Stop"
$Exe = (Resolve-Path $Exe).Path
if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
foreach ($part in "examples\golden_line", "examples\opacity_micromaps", "core") {
    $null = robocopy (Join-Path $Source $part) (Join-Path $Work $part) /E /XD __jit /NFL /NDL /NJH /NJS /NP
}
$main = Join-Path $Work "examples\golden_line\golden_line.ts"
$cache = Join-Path $Work "cache"

function Invoke-Run {
    $line = & "$PSScriptRoot\run-golden-line.ps1" -Exe $Exe -CacheDir $cache -Root $Work -Bin $Bin -Flags "--jit-jobs=$Jobs"
    if ($line -notmatch 'seconds ([\d.]+) mlirgen ([\d.]+)') { throw "no timing: $line" }
    [pscustomobject]@{ Seconds = [double]$Matches[1]; MlirGen = [double]$Matches[2] }
}

function Get-Median([double[]]$values) {
    $sorted = $values | Sort-Object
    $sorted[[int][Math]::Floor($sorted.Count / 2)]
}

$cold = @(); $edit = @()
for ($run = 0; $run -lt $Runs; $run++) {
    if (Test-Path $cache) { Remove-Item -Recurse -Force $cache }
    New-Item -ItemType Directory -Force $cache | Out-Null
    $cold += Invoke-Run
    Add-Content -Path $main -Value "// edit $run"
    $edit += Invoke-Run
}

"cold  seconds {0:F2} mlirgen {1:F2}" -f (Get-Median $cold.Seconds), (Get-Median $cold.MlirGen)
"edit  seconds {0:F2} mlirgen {1:F2}" -f (Get-Median $edit.Seconds), (Get-Median $edit.MlirGen)
