# Each program shows tslang's product name and the same product version (tslang/cmake/version_details.cmake): signing a
# release refuses a program that does not (docs/code-signing.md).
#   version-details.ps1 <version> <file>...
$version, $files = $args
$bad = 0
foreach ($file in $files) {
    $v = (Get-Item $file).VersionInfo
    "$($v.OriginalFilename): $($v.ProductName) $($v.ProductVersion), $($v.FileDescription)"
    if ($v.ProductName -ne 'tslang' -or $v.ProductVersion -ne $version -or $v.OriginalFilename -ne (Split-Path $file -Leaf)) {
        "wrong details: $file, expected tslang $version"; $bad = 1
    }
}
if (!$files) { 'no files given'; $bad = 1 }
exit $bad
