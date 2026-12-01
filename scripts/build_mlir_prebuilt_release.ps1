# Builds the prebuilt MLIR archive that install_llvm_prebuilt_release.ps1 installs - run once per
# LLVM version, by hand, then upload the archive as the asset of the release named in
# Get-MlirArchiveUrl (llvm_prebuilt_common.ps1). Background there.
#
# MLIR is built standalone (mlir/ and cmake/ from the matching llvm-project source release) against
# the official LLVM package, Release, static CRT, and installed into an empty prefix. That install,
# plus the zlib, zstd and libxml2 static libraries the package links but does not ship, is the
# archive: its CMake package finds LLVM relative to itself, so unpacked over the official package
# it needs no absolute paths. About 10 minutes at -j20; far longer on a 4-core CI runner,
# which is why CI downloads the result instead.
param(
    [string]$Version = "23.1.6",
    [string]$WorkDir = "",
    [string]$Out = "",
    [string]$Generator = "Visual Studio 18 2026",
    [int]$Jobs = [Environment]::ProcessorCount
)

. (Join-Path $PSScriptRoot "llvm_prebuilt_common.ps1")

$repoRoot = Split-Path -Parent $PSScriptRoot
# Short by default: MSBuild's file tracker fails on paths past MAX_PATH, and MLIR's build tree is deep.
if ($WorkDir -eq "") { $WorkDir = Join-Path $repoRoot "__build\llvm-prebuilt" }
$WorkDir = [IO.Path]::GetFullPath($WorkDir)
if ($Out -eq "") { $Out = Join-Path $WorkDir (Get-MlirArchiveName $Version) }
$Out = [IO.Path]::GetFullPath($Out)
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

# 1. The official package to build against.
$llvmPrefix = Join-Path $WorkDir "llvm"
Install-OfficialLlvm $Version $llvmPrefix $WorkDir

# 2. Sources: mlir/ plus the shared cmake/ modules it includes, and llvm/ (with third-party/ and libc/,
#    whose common headers LLVM's configure requires) for the GPU backends the package leaves out (step 5).
$srcRoot = Join-Path $WorkDir "llvm-project-$Version.src"
if (-not (Test-Path (Join-Path $srcRoot "mlir\CMakeLists.txt")) -or
    -not (Test-Path (Join-Path $srcRoot "llvm\CMakeLists.txt")) -or
    -not (Test-Path (Join-Path $srcRoot "libc\CMakeLists.txt"))) {
    $sources = Get-LlvmAsset $Version "llvm-project-$Version.src.tar.xz" $WorkDir
    Write-Host "Unpacking mlir/, llvm/, third-party/, libc/ and cmake/ from $sources"
    Invoke-Checked "Unpacking the sources" {
        & $script:tar -xf $sources -C $WorkDir "llvm-project-$Version.src/mlir" "llvm-project-$Version.src/cmake" `
            "llvm-project-$Version.src/llvm" "llvm-project-$Version.src/third-party" "llvm-project-$Version.src/libc"
    }
}

$buildDir = Join-Path $WorkDir "mlir-build"
$mlirPrefix = Join-Path $WorkDir "mlir-install"
if (Test-Path $mlirPrefix) { Remove-Item -Recurse -Force $mlirPrefix }

# 3. The link dependencies the package does not ship (see $linkDependencies), into the archive's
#    prefix and into the package being built against: its LLVMConfig.cmake finds them there.
$depsPrefix = Join-Path $WorkDir "deps-install"
if (Test-Path $depsPrefix) { Remove-Item -Recurse -Force $depsPrefix }
foreach ($dep in $script:linkDependencies) {
    $archive = Get-Download $dep.Url $WorkDir
    $hash = (Get-FileHash -Algorithm SHA256 $archive).Hash
    if ($hash -ne $dep.Sha256) { throw "$archive has SHA-256 $hash, expected $($dep.Sha256)" }
    $srcDir = Join-Path $WorkDir "$($dep.Name)-src"
    if (Test-Path $srcDir) { Remove-Item -Recurse -Force $srcDir }
    New-Item -ItemType Directory -Force -Path $srcDir | Out-Null
    Invoke-Checked "Unpacking $($dep.Name)" { & $script:tar -xf $archive -C $srcDir --strip-components=1 }
    # the flags llvm/utils/release/build_llvm_release.bat builds each with
    $flags = switch ($dep.Name) {
        "zlib" { @("-DZLIB_BUILD_TESTING=OFF", "-DZLIB_BUILD_SHARED=OFF", "-DZLIB_BUILD_STATIC=ON", "-DZLIB_INSTALL=ON") }
        "zstd" { @("-DZSTD_BUILD_PROGRAMS=OFF", "-DZSTD_BUILD_TESTS=OFF", "-DZSTD_BUILD_STATIC=ON", "-DZSTD_BUILD_SHARED=OFF") }
        "libxml2" { @("-DBUILD_SHARED_LIBS=OFF") + (@(
            "C14N", "CATALOG", "DEBUG", "DOCB", "FTP", "HTML", "HTTP", "ICONV", "ICU", "ISO8859X", "LEGACY",
            "LZMA", "MEM_DEBUG", "MODULES", "PATTERN", "PROGRAMS", "PUSH", "PYTHON", "READER", "REGEXPS",
            "RUN_DEBUG", "SCHEMAS", "SCHEMATRON", "TESTS", "THREAD_ALLOC", "VALID", "WRITER", "XINCLUDE",
            "XPATH", "XPTR", "ZLIB") | ForEach-Object { "-DLIBXML2_WITH_$_=OFF" }) +
            @("-DLIBXML2_WITH_OUTPUT=ON", "-DLIBXML2_WITH_SAX1=ON", "-DLIBXML2_WITH_THREADS=ON", "-DLIBXML2_WITH_TREE=ON") }
    }
    $cmakeDir = if ($dep.Name -eq "zstd") { Join-Path $srcDir "build\cmake" } else { $srcDir }
    $depBuild = Join-Path $WorkDir "$($dep.Name)-build"
    Invoke-Checked "Configuring $($dep.Name)" {
        cmake -S $cmakeDir -B $depBuild -G $Generator -A x64 -Thost=x64 -Wno-dev `
            "-DCMAKE_INSTALL_PREFIX=$(($depsPrefix -replace '\\', '/'))" `
            -DCMAKE_BUILD_TYPE=Release `
            -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded `
            -DCMAKE_POLICY_DEFAULT_CMP0091=NEW `
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" `
            @flags
    }
    Invoke-Checked "Building $($dep.Name)" { cmake --build $depBuild --config Release --target install -j $Jobs }
    if (-not (Test-Path (Join-Path $depsPrefix "lib\$($dep.Library)"))) {
        throw "$($dep.Name) did not install lib\$($dep.Library)"
    }
    $licenses = Join-Path $depsPrefix "share\licenses\$($dep.Name)"
    New-Item -ItemType Directory -Force -Path $licenses | Out-Null
    Copy-Item (Join-Path $srcDir $dep.License) $licenses
}
# only the static libraries, their headers and licenses: no CMake packages, pkg-config files or tools
$depsArchive = Join-Path $WorkDir "deps-archive"
if (Test-Path $depsArchive) { Remove-Item -Recurse -Force $depsArchive }
New-Item -ItemType Directory -Force -Path (Join-Path $depsArchive "lib") | Out-Null
foreach ($dep in $script:linkDependencies) { Copy-Item (Join-Path $depsPrefix "lib\$($dep.Library)") (Join-Path $depsArchive "lib") }
Copy-Item -Recurse (Join-Path $depsPrefix "include") $depsArchive
Copy-Item -Recurse (Join-Path $depsPrefix "share") $depsArchive
Copy-Item -Recurse -Force (Join-Path $depsArchive "*") $llvmPrefix

# 4. MLIR into an empty prefix. LLVM_BUILD_UTILS is off in the package's LLVMConfig, and without
#    it mlir-tblgen is built but not installed.
Invoke-Checked "Configuring MLIR" {
    cmake -S (Join-Path $srcRoot "mlir") -B $buildDir -G $Generator -A x64 -Thost=x64 -Wno-dev `
        "-DLLVM_DIR=$(($llvmPrefix -replace '\\', '/'))/lib/cmake/llvm" `
        "-DCMAKE_INSTALL_PREFIX=$(($mlirPrefix -replace '\\', '/'))" `
        -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded `
        -DLLVM_BUILD_UTILS=ON `
        -DLLVM_INCLUDE_TESTS=OFF `
        -DMLIR_INCLUDE_TESTS=OFF `
        -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF `
        -DMLIR_ENABLE_BINDINGS_PYTHON=OFF
}
Invoke-Checked "Building MLIR" { cmake --build $buildDir --config Release --target install -j $Jobs }
foreach ($required in @("lib\cmake\mlir\MLIRConfig.cmake", "bin\mlir-tblgen.exe")) {
    if (-not (Test-Path (Join-Path $mlirPrefix $required))) { throw "MLIR install is missing $required" }
}

# 5. The GPU backends gpuLaunch compiles for that the package does not have (it has NVPTX): AMDGPU
#    (AMD) and SPIRV (Intel). Only their libraries, from an LLVM configured for those two targets with
#    the package's flags (Release, /MT, no assertions, RTTI or EH), so they link against the package's
#    own LLVM libraries. Their CMake targets go beside the package's exports as
#    LLVMExports-gputargets.cmake (LLVMExports.cmake includes every LLVMExports-*.cmake), and
#    install_llvm_prebuilt_release.ps1 adds them to LLVM_TARGETS_TO_BUILD (Register-GpuTargets).
$gpuBuild = Join-Path $WorkDir "gpu-targets-build"
Invoke-Checked "Configuring the GPU backends" {
    cmake -S (Join-Path $srcRoot "llvm") -B $gpuBuild -G $Generator -A x64 -Thost=x64 -Wno-dev `
        -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded `
        "-DLLVM_TARGETS_TO_BUILD=$($script:gpuTargets -join ';')" `
        -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_ENABLE_RTTI=OFF -DLLVM_ENABLE_EH=OFF `
        -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF `
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF
}
$gpuLibraries = $script:gpuTargetLibraries
Invoke-Checked "Building the GPU backends" {
    cmake --build $gpuBuild --config Release -j $Jobs --target @gpuLibraries
}
# what each links, as LLVM itself says it (the build tree's exports), so the list follows the version
$buildExports = [IO.File]::ReadAllText((Join-Path $gpuBuild "lib\cmake\llvm\LLVMExports.cmake"))
$gpuExports = "# The GPU backends gpuLaunch compiles for (AMDGPU, SPIRV), built by build_mlir_prebuilt_release.ps1`n" +
    "# with the official package's flags. Included by LLVMExports.cmake, with _IMPORT_PREFIX set.`n"
foreach ($library in $gpuLibraries) {
    $file = Join-Path $gpuBuild "Release\lib\$library.lib"
    if (-not (Test-Path $file)) { throw "the GPU backend build has no $file" }
    Copy-Item $file (Join-Path $mlirPrefix "lib")
    $match = [regex]::Match($buildExports,
        "set_target_properties\($library PROPERTIES\s+INTERFACE_LINK_LIBRARIES `"([^`"]*)`"")
    if (-not $match.Success) { throw "the GPU backend build's exports do not say what $library links" }
    $gpuExports += "if(NOT TARGET $library)`n" +
        "  add_library($library STATIC IMPORTED)`n" +
        "  set_target_properties($library PROPERTIES`n" +
        "    INTERFACE_LINK_LIBRARIES `"$($match.Groups[1].Value)`"`n" +
        "    IMPORTED_CONFIGURATIONS RELEASE`n" +
        "    IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE CXX`n" +
        "    IMPORTED_LOCATION_RELEASE `"`${_IMPORT_PREFIX}/lib/$library.lib`")`n" +
        "endif()`n"
}
$gpuExportsDir = Join-Path $mlirPrefix "lib\cmake\llvm"
New-Item -ItemType Directory -Force -Path $gpuExportsDir | Out-Null
[IO.File]::WriteAllText((Join-Path $gpuExportsDir $script:gpuExportsFile), $gpuExports)

# 6. The archive: MLIR, the GPU backends and the link dependencies.
Copy-Item -Recurse -Force (Join-Path $depsArchive "*") $mlirPrefix
if (Test-Path $Out) { Remove-Item -Force $Out }
Invoke-Checked "Packing MLIR" { & $script:tar -cJf $Out -C $mlirPrefix . }
Write-Host "Wrote $Out ($([math]::Round((Get-Item $Out).Length / 1MB)) MB)"
Write-Host "Upload it as $(Get-MlirArchiveUrl $Version)"
