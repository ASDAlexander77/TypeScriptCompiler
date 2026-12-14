// inline_asm's flags, its last argument when written as an object literal: `volatile` is LLVM's `sideeffect`,
// `intel` its Intel syntax, `alignStack` its `alignstack`. Asm of no result is `sideeffect` unless
// `volatile: false` takes it off. Checked in the LLVM IR (--emit=llvm), so it runs on no machine.
function main() {
    inline_asm("pause", "");
    inline_asm("nop", "", { volatile: false });
    const v: i64 = -42;
    const r1 = inline_asm<i64>("mov $0, 7", "=r", { intel: true });
    const r2 = inline_asm<i64>("xor $0, $0", "=r,r", v, { alignStack: true, volatile: true });
    print(r1, r2);
}
