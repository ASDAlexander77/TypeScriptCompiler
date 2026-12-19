// An element of an array of functions, read straight into a call of a callback that calls it (`g(acc, fs[i])`: reduce
// over an array of functions given as a parameter, #1978): held across the call, as `const f = fs[i]; g(acc, f)` was
// (under -mm=own a borrow the callback may release was refused, inside the library's reduce).
type F = (x: number) => number;

function fold(fs: F[], g: (acc: number, f: F) => number, initial: number) {
    let acc = initial;
    for (let i = 0; i < fs.length; i++) acc = g(acc, fs[i]);
    return acc;
}

function compose(fs: F[]) {
    return fold(fs, (acc, f) => f(acc), 5);
}

function first(fs: F[], g: (acc: number, f: F) => number) {
    return g(5, fs[0]);
}

function main() {
    const fs: F[] = [(x: number) => x + 1, (x: number) => x * 2];
    assert(compose(fs) == 12, "folded");
    assert(first(fs, (a, f) => f(a)) == 6, "one element");
    print("done.");
}
