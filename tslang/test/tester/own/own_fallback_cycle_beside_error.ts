// -mm=own --own-fallback=count still rejects: a function that counts an object moved into itself (`n.self = n`, a
// cycle the flag counts and warns about) and returns the closure a default value made over a parameter.
// The function is not built, so its count is not reported: the cycle's "counts this object here" was given before
// the function's checks ran, beside the error.
class N {
    self: N | null = null;
    constructor(public v: number) {}
}
function f(c: N, g = () => c.v) {
    const n = new N(1);
    n.self = n;
    return g;
}
function main() {
    print(f(new N(2))());
}
