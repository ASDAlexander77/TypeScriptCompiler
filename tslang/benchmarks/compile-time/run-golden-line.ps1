# Compiles native_ts_graphics' golden_line under the JIT and stops the program once its compile is done: the
# --mlir-timing report is printed before the program's own time begins (jit.cpp), so the process is stopped as
# soon as the report's Total line is out. Prints `seconds <wall> mlirgen <seconds>`.
#
#   pwsh run-golden-line.ps1 -Exe <tslang.exe> -CacheDir <folder> [-Flags --jit-jobs=16] [-Root <ntg copy>]
#
# -Root: the native_ts_graphics tree to compile (default I:\native_ts_graphics); jit-golden-line.ps1 passes a
# copy it may edit. The shared libraries are always read from the real tree's build-release-own\bin.
param(
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$CacheDir,
    [string[]]$Flags = @(),
    [string]$Root = "I:\native_ts_graphics",
    [string]$Bin = "I:\native_ts_graphics\build-release-own\bin",
    [string]$DefaultLib = "I:/tslang",
    [int]$TimeoutSeconds = 300
)

$ErrorActionPreference = "Stop"
$source = Join-Path $Root "examples\golden_line\golden_line.ts"
$log = Join-Path ([IO.Path]::GetTempPath()) ("tslang-gl-" + [guid]::NewGuid().ToString("N") + ".txt")
$arguments = @("--mlir-timing", "--jit-cache-dir=$CacheDir", "--default-lib-path=$DefaultLib",
    "--shared-libs=$Bin\donut_interop_shared.dll", "--shared-libs=$Bin\nri_interop.dll") + $Flags + @("`"$source`"", "--", "-dx12")

$watch = [Diagnostics.Stopwatch]::StartNew()
$process = Start-Process -FilePath $Exe -ArgumentList $arguments -WorkingDirectory $Root -PassThru -NoNewWindow `
    -RedirectStandardError $log -RedirectStandardOutput "$log.out"
$done = $false
while (-not $process.HasExited -and $watch.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
    Start-Sleep -Milliseconds 50
    # (a run that compiled nothing prints a report of no time: "(-nan(ind)%)  Total")
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern '\((100\.0|-nan\(ind\))%\)\s+Total' -Quiet)) {
        $done = $true
        break
    }
}
$seconds = $watch.Elapsed.TotalSeconds
if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
$process.WaitForExit()

$text = Get-Content $log -Raw
Remove-Item -Force $log, "$log.out" -ErrorAction SilentlyContinue
if (-not $done) {
    throw "golden_line did not print its compile report in ${TimeoutSeconds}s:`n$text"
}

# the wall-time column of the "MLIR generation" line
$mlirgen = 0.0
if ($text -match '(?m)^\s*[\d.]+\s+\([\s\d.]+%\)\s+([\d.]+)\s+\([\s\d.]+%\)\s+MLIR generation') {
    $mlirgen = [double]$Matches[1]
}
Write-Output ("seconds {0:F2} mlirgen {1:F2}" -f $seconds, $mlirgen)
