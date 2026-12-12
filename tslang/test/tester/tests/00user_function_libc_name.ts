// A function the program defines under a C library name is the program's: with optimisation on, LLVM's library-call
// folding took a call to it for the C one (`round(1)` gave 1, `sqrt(4)` 2, `floor(2)` 2; GitHub #1270). Kept as
// calls (`@noinline`, and a body with a `try` the inliner leaves alone), so the calls reach that folding.
@noinline function round(i: number): number { return i * 10 + 1; }
@noinline function sqrt(i: number): number { return i + 100; }
@noinline function floor(i: number): number { return i + 0.75; }
@noinline function fabs(i: number): number { return -i; }
function pow(a: number, b: number): number {
    let r: number = 0;
    try {
        r = a * 1000 + b;
    } catch (e) {
        r = -1;
    }
    return r;
}
function main() {
    assert(round(1) == 11, "round");
    assert(sqrt(4) == 104, "sqrt");
    assert(floor(2) == 2.75, "floor");
    assert(fabs(3) == -3, "fabs");
    assert(pow(2, 3) == 2003, "pow");
    print("done.");
}
