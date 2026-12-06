# The least "MLIR generation" wall time of -Runs single-threaded compiles of one file to an object (--mlir-timing):
# steadier than golden_line's JIT runs, whose time moves with the machine's load by half a second either way.
#
#   pwsh mlirgen-min.ps1 -Exe <tslang.exe> [-File <file.ts>] [-Runs 7]
param(
    [Parameter(Mandatory)][string]$Exe,
    [string]$File = "I:\native_ts_graphics\examples\golden_line\golden_line_sound.ts",
    [int]$Runs = 7,
    [string]$DefaultLib = "I:/tslang"
)

$ErrorActionPreference = "Stop"
$obj = Join-Path ([IO.Path]::GetTempPath()) "tslang-mlirgen-min.obj"
$times = @()
Push-Location ([IO.Path]::GetDirectoryName($File))
try {
    for ($run = 0; $run -lt $Runs; $run++) {
        $text = & $Exe "--default-lib-path=$DefaultLib" --emit=obj --mlir-timing --mlir-disable-threading "-o=$obj" $File 2>&1 | Out-String
        # (single-threaded: one column, the wall time)
        if ($text -match '(?m)([\d.]+)\s+\([\s\d.]+%\)\s+MLIR generation') {
            $times += [double]$Matches[1]
        }
        else {
            throw "no MLIR generation line:`n$text"
        }
    }
}
finally { Pop-Location }
"mlirgen min {0:F3} median {1:F3}" -f ($times | Measure-Object -Minimum).Minimum, (($times | Sort-Object)[[int][Math]::Floor($times.Count / 2)])
