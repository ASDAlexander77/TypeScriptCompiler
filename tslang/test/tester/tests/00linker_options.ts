// linker_options(...): its strings become the module's `!llvm.linker.options`, which LLVM writes into the object
// file for the linker (on Windows its `.drectve` section). Checked in the LLVM IR (--emit=llvm), so it links nothing.
function main() {
    linker_options("/DEFAULTLIB:libtest");
    linker_options("/INCLUDE:one", "/INCLUDE:two");
}
