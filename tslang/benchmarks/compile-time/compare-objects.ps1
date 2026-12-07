# Do two compilers make the same objects? A check for compile-time work that must not change the code
# (docs/superpowers/specs/2026-12-06-cheap-dry-runs-design.md).
#
#   pwsh compare-objects.ps1 -Baseline <tslang.exe> -New <tslang.exe> [-Models gc,own] [-Di] [-GoldenLine]
#
# Suite mode (default): every tslang/test/tester/tests/*.ts the baseline compiles to `--emit=obj` without an error
# is compiled by both, per model, and the objects compared byte for byte. Both write to the same path one after
# the other: with --di the object names its own path. Prints `differs <model> <file>` per difference, then
# `identical <n> differs <m> skipped <k>`; exit 1 on any difference.
#
# -GoldenLine: fills a --jit-cache-dir per compiler at --jit-jobs=1 and 16 for golden_line (stopping the program
# once its compile report is printed: run-golden-line.ps1) and compares the `object <hash>` lines of the .deps.
param(
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$New,
    [string[]]$Models = @("gc"),
    [switch]$Di,
    [switch]$GoldenLine,
    [string]$Tests = "$PSScriptRoot\..\..\test\tester\tests",
    [string]$DefaultLib = "I:/tslang",
    [string]$Work = "$env:TEMP\tslang-compare-objects",
    [int]$Throttle = 16
)

$ErrorActionPreference = "Stop"
# `pwsh compare-objects.ps1 -Models gc,own` passes one string
$Models = @($Models | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Baseline = (Resolve-Path $Baseline).Path
$New = (Resolve-Path $New).Path

if ($GoldenLine) {
    $failed = 0
    foreach ($jobs in 1, 16) {
        $hashes = @{}
        foreach ($which in "baseline", "new") {
            $exe = if ($which -eq "baseline") { $Baseline } else { $New }
            $cache = Join-Path $Work "gl-$which-$jobs"
            if (Test-Path $cache) { Remove-Item -Recurse -Force $cache }
            New-Item -ItemType Directory -Force $cache | Out-Null
            & "$PSScriptRoot\run-golden-line.ps1" -Exe $exe -CacheDir $cache -Flags "--jit-jobs=$jobs" | Out-Null
            $map = @{}
            foreach ($deps in Get-ChildItem $cache -Filter *.deps) {
                $object = (Select-String -Path $deps.FullName -Pattern '^object ' | Select-Object -First 1).Line
                $source = (Select-String -Path $deps.FullName -Pattern '^source |^path ' | Select-Object -First 1).Line
                $key = if ($source) { $source } else { $deps.Name -replace '\.[0-9a-f]{16}\..*$', '' }
                $map[$key] = $object
            }
            $hashes[$which] = $map
        }
        foreach ($key in $hashes["baseline"].Keys) {
            if ($hashes["baseline"][$key] -ne $hashes["new"][$key]) {
                Write-Output "differs golden_line jobs=$jobs $key"
                $failed++
            }
        }
        Write-Output "golden_line jobs=$jobs files $($hashes["baseline"].Count) vs $($hashes["new"].Count)"
        if ($hashes["baseline"].Count -ne $hashes["new"].Count -or $hashes["baseline"].Count -eq 0) { $failed++ }
    }
    if ($failed) { exit 1 }
    exit 0
}

$files = Get-ChildItem (Resolve-Path $Tests) -Filter *.ts | Select-Object -ExpandProperty FullName
$results = foreach ($model in $Models) {
    $flags = @("--emit=obj", "--default-lib-path=$DefaultLib")
    if ($model -ne "gc") { $flags += "-mm=$model" }
    if ($Di) { $flags += "--di" }
    $dir = Join-Path $Work $model
    New-Item -ItemType Directory -Force $dir | Out-Null
    $files | ForEach-Object -ThrottleLimit $Throttle -Parallel {
        $file = $_
        $f = $using:flags
        $base = $using:Baseline
        $new = $using:New
        $name = [IO.Path]::GetFileNameWithoutExtension($file)
        $obj = Join-Path $using:dir "$name.obj"
        $saved = Join-Path $using:dir "$name.base.obj"
        Push-Location ([IO.Path]::GetDirectoryName($file))
        try {
            & $base @f "-o=$obj" $file *> $null
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $obj)) { return "skipped $using:model $name" }
            Move-Item -Force $obj $saved
            & $new @f "-o=$obj" $file *> $null
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $obj)) { return "differs $using:model $name (new compiler failed)" }
            if ((Get-FileHash $obj).Hash -eq (Get-FileHash $saved).Hash) { "identical $using:model $name" }
            else { "differs $using:model $name" }
        }
        finally { Pop-Location }
    }
}

$differs = @($results | Where-Object { $_ -like "differs*" })
$differs | ForEach-Object { Write-Output $_ }
$identical = @($results | Where-Object { $_ -like "identical*" }).Count
$skipped = @($results | Where-Object { $_ -like "skipped*" }).Count
Write-Output "identical $identical differs $($differs.Count) skipped $skipped"
if ($differs.Count) { exit 1 }
exit 0
