// #2402: every generator object has a `throw`, which only throws. Under rc it was taken for a function that keeps what
// it returns, and every call through a function value in the program then kept its result for good.
function* upTo(n: number) {
    for (let i = 0; i < n; i++) yield i;
}

function use(f: () => string): number {
    return f().length;
}

function main() {
    let t = 0;
    for (const v of upTo(4)) t += v;
    assert(t == 6);
    for (let i = 0; i < 10; i++) assert(use(() => "ab" + i) == 3);
    print("done.");
}
