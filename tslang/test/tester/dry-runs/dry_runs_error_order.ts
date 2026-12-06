// Errors in the bodies of functions whose return types are declared, and one at the top level after them. The
// module's discovery pass no longer generates those bodies (cheap dry runs 1a-ii), so it no longer stops at the
// first that fails: the real pass reports each of them, the one the discovery pass used to stop at (15:12, the
// only one reported before) among them (test-dry-runs-error-order). Not in tests/: the ownership verifier
// compiles every file there.

function first(a: number): number {
    const s: string = 1;
    return a;
}

function takesTwo(a: number, b: number): number {
    return a + b;
}

function second(a: number): number {
    return takesTwo(a);
}

const late: number = "late";

function main() {
    print(first(1), second(2), late);
}
