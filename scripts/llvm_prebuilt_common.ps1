# Shared by build_mlir_prebuilt_release.ps1 and install_llvm_prebuilt_release.ps1 (dot-sourced).
#
# The official LLVM Windows package (clang+llvm-<ver>-x86_64-pc-windows-msvc.tar.xz, a GitHub
# release asset of llvm/llvm-project) carries the LLVM, Clang and LLD libraries with their CMake
# packages, lld/wasm-ld, clang and clang's resource directory, built with the static CRT (/MT) the
# project needs. It has no MLIR at all. build_mlir_prebuilt_release.ps1 builds MLIR standalone
# against it once and packs the MLIR install; install_llvm_prebuilt_release.ps1 unpacks both into
# one prefix, which then has the layout of a prefix made by config_llvm_release_vs.bat +
# build_llvm_release_vs.bat. Nothing is compiled on the machine that installs.
#
# Differences from the custom build: RTTI and EH are off in the LLVM libraries (the project's MSVC
# flags force /GR /EHsc for its own code, which is fine), LLVMSupport brings rpmalloc as the
# process malloc (-INCLUDE:malloc on its CMake target), and there is no Debug variant - Debug still
# needs the custom build.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# Windows' own bsdtar reads and writes .tar.xz; a Git for Windows tar earlier on PATH would need xz
# beside it.
$script:tar = Join-Path $env:SystemRoot "System32\tar.exe"

function Invoke-Checked([string]$what, [scriptblock]$block) {
    & $block
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

# Downloads $url into $dir unless it is already there; returns the file.
function Get-Download([string]$url, [string]$dir) {
    $file = Join-Path $dir ([IO.Path]::GetFileName(([Uri]$url).AbsolutePath))
    if (-not (Test-Path $file)) {
        Write-Host "Downloading $url"
        Invoke-WebRequest -Uri $url -OutFile "$file.part"
        Move-Item "$file.part" $file
    }
    return $file
}

function Get-LlvmAsset([string]$version, [string]$name, [string]$dir) {
    return Get-Download "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/$name" $dir
}

# Unpacks the official package into $prefix (unless it is there) and checks its version.
function Install-OfficialLlvm([string]$version, [string]$prefix, [string]$workDir) {
    $llvmConfig = Join-Path $prefix "lib\cmake\llvm\LLVMConfig.cmake"
    if (-not (Test-Path $llvmConfig)) {
        $package = Get-LlvmAsset $version "clang+llvm-$version-x86_64-pc-windows-msvc.tar.xz" $workDir
        New-Item -ItemType Directory -Force -Path $prefix | Out-Null
        Write-Host "Unpacking $package into $prefix"
        Invoke-Checked "Unpacking the LLVM package" { & $script:tar -xf $package -C $prefix --strip-components=1 }
    }
    if (-not (Select-String -Path $llvmConfig -SimpleMatch "set(LLVM_PACKAGE_VERSION $version)" -Quiet)) {
        throw "$prefix holds an LLVM other than $version (see $llvmConfig)"
    }
    Repair-DiaSdkPath $prefix
    Repair-LinkDependencies $prefix
}

# The libraries the package's LLVM was built with but does not ship: LLVM's release script
# (llvm/utils/release/build_llvm_release.bat) builds them static, /MT, and links them in.
# build_mlir_prebuilt_release.ps1 builds the same versions the same way and packs them into the
# MLIR archive, so they land in the prefix's lib/ and include/.
$script:linkDependencies = @(
    @{ Name = "zlib";    Version = "1.3.2";  Library = "zs.lib";
       Url = "https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz";
       Sha256 = "bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16"; License = "LICENSE" },
    @{ Name = "zstd";    Version = "1.5.7";  Library = "zstd_static.lib";
       Url = "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz";
       Sha256 = "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3"; License = "LICENSE" },
    @{ Name = "libxml2"; Version = "2.9.12"; Library = "libxml2s.lib";
       Url = "https://gitlab.gnome.org/GNOME/libxml2/-/archive/v2.9.12/libxml2-v2.9.12.tar.gz";
       Sha256 = "98bfa7a9a5e2a75638422050740448ee9f02bf4dc2075c9822d7747d5ff9e617"; License = "Copyright" }
)

# From LLVM 23 the package's LLVMConfig.cmake finds zlib, zstd, libxml2 and the DIA SDK with
# find_package, and its exported targets link ZLIB::ZLIB, zstd::libzstd_static, LibXml2::LibXml2 and
# DIASDK::Diaguids; with none of them found, configuring against it fails ("the target was not
# found"). Point those finds at the copies in the prefix (relative to LLVMConfig.cmake, so the
# prefix can move) and the DIA SDK at the Visual Studio CMake is generating for.
function Repair-LinkDependencies([string]$prefix) {
    $config = Join-Path $prefix "lib\cmake\llvm\LLVMConfig.cmake"
    $text = [IO.File]::ReadAllText($config)
    $marker = "# install_llvm_prebuilt_release.ps1:"
    if ($text.Contains($marker)) { return }
    if ($text -notmatch 'find_package\(ZLIB\)') { return }   # an LLVM that still links them by path
    $anchor = "set(LLVM_ENABLE_ZLIB "
    $at = $text.IndexOf($anchor)
    if ($at -lt 0) { throw "$config finds ZLIB but has no '$anchor' line to put the hints before" }
    $hints = @"
$marker the libraries the package was built with, from the MLIR archive
get_filename_component(_TSLANG_LLVM_PREFIX "`${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(ZLIB_INCLUDE_DIR "`${_TSLANG_LLVM_PREFIX}/include" CACHE PATH "")
set(ZLIB_LIBRARY "`${_TSLANG_LLVM_PREFIX}/lib/zs.lib" CACHE FILEPATH "")
set(ZLIB_LIBRARY_RELEASE "`${_TSLANG_LLVM_PREFIX}/lib/zs.lib" CACHE FILEPATH "")
set(zstd_INCLUDE_DIR "`${_TSLANG_LLVM_PREFIX}/include" CACHE PATH "")
set(zstd_LIBRARY "`${_TSLANG_LLVM_PREFIX}/lib/zstd_static.lib" CACHE FILEPATH "")
set(LIBXML2_INCLUDE_DIR "`${_TSLANG_LLVM_PREFIX}/include/libxml2" CACHE PATH "")
set(LIBXML2_LIBRARY "`${_TSLANG_LLVM_PREFIX}/lib/libxml2s.lib" CACHE FILEPATH "")
if(NOT DEFINED MSVC_DIA_SDK_DIR AND NOT DEFINED ENV{VSINSTALLDIR} AND CMAKE_GENERATOR_INSTANCE)
  set(MSVC_DIA_SDK_DIR "`${CMAKE_GENERATOR_INSTANCE}/DIA SDK" CACHE PATH "Path to the DIA SDK")
endif()


"@ -replace "`r`n", "`n"
    [IO.File]::WriteAllText($config, $text.Insert($at, $hints))
    Write-Host "LLVMConfig.cmake: zlib, zstd, libxml2 and the DIA SDK found in $prefix"
}

# LLVMDebugInfoPDB's exported link line names the DIA SDK at the path it had on the machine that
# built the package (llvm/llvm-project#86250), so every link that pulls it in fails with LNK1181.
# Point it at this machine's Visual Studio.
function Repair-DiaSdkPath([string]$prefix) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = & $vswhere -latest -products * -property installationPath
    $diaGuids = Join-Path $vsPath "DIA SDK\lib\amd64\diaguids.lib"
    if (-not (Test-Path $diaGuids)) { throw "DIA SDK not found at $diaGuids" }
    $exports = Join-Path $prefix "lib\cmake\llvm\LLVMExports.cmake"
    $text = [IO.File]::ReadAllText($exports)
    $fixed = [regex]::Replace($text, '[^";]*/DIA SDK/lib/amd64/diaguids\.lib', ($diaGuids -replace '\\', '/'))
    if ($fixed -ne $text) {
        [IO.File]::WriteAllText($exports, $fixed)
        Write-Host "LLVMExports.cmake: DIA SDK -> $diaGuids"
    }
}

# The GPU backends the package leaves out (it has NVPTX, for NVIDIA): AMDGPU for AMD GPUs and SPIRV for
# Intel's, which tslang's gpuLaunch compiles kernels for (tslang/gpu.cpp). build_mlir_prebuilt_release.ps1
# builds their libraries into the MLIR archive with the CMake targets in $gpuExportsFile; only the
# libraries tslang links (tslang/CMakeLists.txt), not the targets' AsmParser or Disassembler.
$script:gpuTargets = @("AMDGPU", "SPIRV")
$script:gpuTargetLibraries = @(
    "LLVMAMDGPUCodeGen", "LLVMAMDGPUDesc", "LLVMAMDGPUInfo", "LLVMAMDGPUUtils",
    "LLVMSPIRVCodeGen", "LLVMSPIRVDesc", "LLVMSPIRVInfo", "LLVMSPIRVAnalysis")
$script:gpuExportsFile = "LLVMExports-gputargets.cmake"

# The MLIR archive brought the GPU backends' libraries and targets: name them in LLVM_TARGETS_TO_BUILD,
# which tslang/CMakeLists.txt reads to link them. An archive without them leaves the package as it is.
function Register-GpuTargets([string]$prefix) {
    if (-not (Test-Path (Join-Path $prefix "lib\cmake\llvm\$($script:gpuExportsFile)"))) { return }
    $config = Join-Path $prefix "lib\cmake\llvm\LLVMConfig.cmake"
    $text = [IO.File]::ReadAllText($config)
    $match = [regex]::Match($text, 'set\(LLVM_TARGETS_TO_BUILD ([^)]*)\)')
    if (-not $match.Success) { throw "$config sets no LLVM_TARGETS_TO_BUILD" }
    $targets = [Collections.Generic.List[string]]($match.Groups[1].Value -split ';')
    foreach ($target in $script:gpuTargets) { if (-not $targets.Contains($target)) { $targets.Add($target) } }
    $line = "set(LLVM_TARGETS_TO_BUILD $($targets -join ';'))"
    if ($line -ne $match.Value) {
        [IO.File]::WriteAllText($config, $text.Remove($match.Index, $match.Length).Insert($match.Index, $line))
        Write-Host "LLVMConfig.cmake: $line"
    }
}

# The MLIR archive's name, and where install_llvm_prebuilt_release.ps1 looks for it by default.
function Get-MlirArchiveName([string]$version) { return "mlir-$version-x86_64-pc-windows-msvc-mt.tar.xz" }
function Get-MlirArchiveUrl([string]$version) {
    return "https://github.com/ASDAlexander77/TypeScriptCompiler/releases/download/llvm-$version-mlir/$(Get-MlirArchiveName $version)"
}
