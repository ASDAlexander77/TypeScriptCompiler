// A callback that captures and throws: a call of a function value was matched with the functions of its own signature
// only, not with a closure's, which has the box of its captures in front. Such a call was taken not to throw, and no
// function on the way out gave back what it held (rc, own: AddressSanitizer reports the leaks).
// And the length of a `const` text captured by a callback, captured again: 8 bytes were stored into a field of 4

let calls = 0;

function text(i: number): string {
    return "a text of its own " + i;
}

function risky(n: number) {
    calls++;
    if (n > 0) throw n;
}

function call(f: () => void) {
    f();
}

function callWith(f: (x: number) => void) {
    f(1);
}

function callString(f: () => string): string {
    const mine = text(5);
    const result = f();
    return result + mine.length;
}

class Holder {
    constructor(public t: string) {}
    go() { risky(this.t.length); }
}

function inlineArrow(i: number) {
    const r = text(i);
    call(() => { risky(r.length); });
}

function namedArrow(i: number) {
    const r = text(i);
    const f = () => { risky(r.length); };
    call(f);
}

function withParameter(i: number) {
    const r = text(i);
    callWith(x => { risky(r.length + x); });
}

function withResult(i: number) {
    const r = text(i);
    const u = callString(() => { risky(r.length); return "a"; });
    print(u);
}

function method(i: number) {
    const h = new Holder(text(i));
    call(() => h.go());
}

function twoLevels(i: number) {
    const r = text(i);
    call(() => {
        const inner = text(i + 1);
        call(() => { risky(r.length + inner.length); });
    });
}

function mapped(i: number) {
    const r = text(i);
    // (lazy without the default library: walked)
    for (const one of [1, 2].map(x => { risky(x - 1); return r + x; })) {
        assert(one.length == r.length + 1, "one");
    }
}

function caughtHere(i: number): string {
    const r = text(i);
    try {
        call(() => { risky(r.length); });
    } catch (e) {
        return r;
    }

    return "";
}

function inLoop(i: number): number {
    let n = 0;
    for (let k = 0; k < 3; k++) {
        const r = text(i + k);
        try {
            call(() => { risky(r.length); });
        } catch (e) {
            n += r.length;
        }
    }

    return n;
}

function thrown(run: (i: number) => void): number {
    let n = 0;
    for (let i = 0; i < 3; i++) {
        try {
            run(i);
        } catch (e) {
            n++;
        }
    }

    return n;
}

let seen = 0;

function use(g: () => number) {
    seen += g();
}

function lengthTwice() {
    const s = "abc";
    const joined = "abc" + 1;
    call(() => {
        const n = s.length;
        const m = joined.length;
        use(() => n);
        use(() => n * 100 + m * 10);
        let k = joined.length;
        const less = () => { k -= 5; return k; };
        use(less);
        assert(k == -1, "k");
    });
}

function main() {
    assert(thrown(inlineArrow) == 3, "inlineArrow");
    assert(thrown(namedArrow) == 3, "namedArrow");
    assert(thrown(withParameter) == 3, "withParameter");
    assert(thrown(withResult) == 3, "withResult");
    assert(thrown(method) == 3, "method");
    assert(thrown(twoLevels) == 3, "twoLevels");
    assert(thrown(mapped) == 3, "mapped");
    assert(caughtHere(1) == "a text of its own 1", "caughtHere");
    assert(inLoop(1) == 57, "inLoop");
    assert(calls == 28, "calls");

    lengthTwice();
    assert(seen == 3 + 340 - 1, "seen");

    print("done.");
}
