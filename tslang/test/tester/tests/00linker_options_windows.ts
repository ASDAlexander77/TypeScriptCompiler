// linker_options("/DEFAULTLIB:version.lib") links the program with a library it is not linked with by default: without
// it, GetFileVersionInfoSizeA is an unresolved external (LNK2019). Windows only (the `.drectve` section).
linker_options("/DEFAULTLIB:version.lib");

declare function GetFileVersionInfoSizeA(name: string, handle: u64): u32;

function main() {
    const n = GetFileVersionInfoSizeA("C:\\Windows\\System32\\kernel32.dll", 0);
    assert(n > 0, "kernel32.dll has version information");
    print("done.");
}
