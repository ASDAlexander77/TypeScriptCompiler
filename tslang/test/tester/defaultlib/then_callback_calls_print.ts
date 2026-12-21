// a callback that calls print with more values than the callback has parameters: `print` was made a function of the
// callback's one parameter, "Expected 1 arguments, but got 2" (#2074)
function two(a: string, b: number) { print(a, b); }
function main() {
    Promise.resolve(1).then(v => print("a", v));
    Promise.resolve(2).then(v => two("t", v));
    const r = (5).then(v => print("x", v, v + 1));
    [1, 2].forEach(v => print("e", v, "!"));
    print("ALL DONE");
}
