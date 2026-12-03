// -mm=own --own-fallback=count still rejects: a function that counts an object moved into itself (`n.self = n`, a
// cycle the flag counts and warns about) and refuses a string an escaping closure captured and that is used after.
// The function is not built, so its count is not reported: the cycle's "counts this object here" was given before
// the function's checks ran, beside the error.
class N {
    self: N | null = null;
    constructor(public v: number) {}
}
function f() {
    const n = new N(1);
    n.self = n;
    let s = "a" + n.v;
    const c = () => s;
    s = "b";
    return c;
}
function main() {
    print(f()());
}
