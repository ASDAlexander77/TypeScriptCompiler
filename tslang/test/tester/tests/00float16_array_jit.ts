// A Float16Array's elements are converted by compiler-rt's f16 helpers (__truncdfhf2, __extendhfdf2, ...), which
// LLVM calls in unoptimized code: the JIT found them under -mm=gc alone, where TypeScriptRuntime.dll is loaded
function main() {
    const h = new Float16Array(4);
    let v = 0.5;
    for (let i = 0; i < 4; i++) {
        h[i] = v;
        v = v * 3;
    }
    assert(h[0] == 0.5 && h[1] == 1.5 && h[3] == 13.5, "float16 elements");
    const f: f32 = 2.25;
    h.fill(f);
    assert(h[2] == 2.25, "float16 fill from f32");
    h[1] = 1 / 3;
    assert(h[1] > 0.333 && h[1] < 0.334, "rounded to half precision");
    print("done.");
}
