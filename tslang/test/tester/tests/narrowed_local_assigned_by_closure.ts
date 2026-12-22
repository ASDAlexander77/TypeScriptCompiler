// #2093: a local narrowed by a test and assigned by a closure is read at each use: the call in between may have given
// it another value

class P {
    constructor(public n: number) {}
}

function union() {
    let x: number | string = "a";
    const set = (v: number | string) => { x = v; };
    set(1);
    if (typeof x == "number") {
        set(7);
        assert(x == 7, "the same type");
        assert(x + 1 == 8, "+");
        const read = () => x;
        set(9);
        assert(read() == 9, "read by another closure");
        x += 1;
        assert(x == 10, "+=");
        x++;
        assert(x == 11, "++");
    }

    set("b");
    if (typeof x == "string") {
        set("later");
        assert(x.length == 5, "a string's length");
        set(12);
        assert(`${x}` == "12", "a number read as a string");
    }
}

function object() {
    let p: P | null = null;
    const make = (n: number) => { p = new P(n); };
    make(1);
    if (p != null) {
        make(2);
        assert(p.n == 2, "an object");
        p.n = 5;
        assert(p.n == 5, "a field written");
    }

    assert(p != null && p.n == 5, "&&");
}

function optional() {
    let s: string | undefined = undefined;
    const put = (v: string | undefined) => { s = v; };
    put("abc");
    if (s) {
        put("de");
        assert(s == "de" && s.length == 2, "an optional string");
    }

    let best: number | undefined = undefined;
    const take = (v: number) => {
        if (best == undefined || v > best) {
            best = v;
        }
    };
    take(3);
    take(8);
    take(5);
    assert(best == 8, "the greatest");
}

function loop() {
    let last: P | null = null;
    const next = (n: number) => { last = n < 3 ? new P(n) : null; };
    next(0);
    let sum = 0;
    let i = 1;
    while (last != null) {
        sum += last.n + 1;
        next(i++);
    }

    assert(sum == 6, "a loop");
}

function main() {
    union();
    object();
    optional();
    loop();
    print("done.");
}
