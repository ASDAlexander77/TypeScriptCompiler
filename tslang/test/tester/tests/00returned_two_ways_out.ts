// A local returned on one way, not on another that leaves the function, and on one of two after that (#2836)
class C {
    constructor(public v: number) {}
}

function text(p: string, b: boolean): string {
    const name = p + "x";
    if (!b) {
        return name;
    }

    if (b) {
        return "";
    }

    return p.length > 90 ? p + "y" : name;
}

function pick(p: number, b: number): C {
    const c = new C(p);
    if (b == 0) return c;
    if (b == 1) {
        return new C(7);
    }

    if (b == 2) {
        if (p > 5) {
            return new C(8);
        }

        return new C(9);
    }

    return b == 3 ? new C(p + 1) : c;
}

function pushed(b: number): number {
    const r: C[] = [];
    const c = new C(b);
    if (b == 0) {
        r.push(c);
        return r.length;
    }

    if (b == 1) return 5;
    const d = b > 4 ? c : new C(3);
    return d.v + r.length;
}

function inLoop(b: number): C {
    for (let i = 0; i < 4; i++) {
        const c = new C(i);
        if (i == b) return c;
        if (i == 1) continue;
        if (b == 9) {
            return new C(99);
        }

        if (b + i > 7) {
            return b > 5 ? new C(50) : c;
        }
    }

    return new C(-1);
}

function main() {
    let n = 0;
    for (let k = 0; k < 100; k++) {
        n += text("abc", true).length;
        n += text("abc", false).length;
    }

    assert(n == 400);

    const small = [1, 7, 9, 2, 1, 1];
    const large = [9, 7, 8, 10, 9, 9];
    for (let k = 0; k < 6; k++) {
        assert(pick(1, k).v == small[k]);
        assert(pick(9, k).v == large[k]);
    }

    const counts = [1, 5, 3, 3, 3, 5];
    for (let k = 0; k < 6; k++) assert(pushed(k) == counts[k]);

    const found = [0, 1, 2, 3, -1, 3, 50, 50, 50, 99, 50];
    for (let k = 0; k < 11; k++) assert(inLoop(k).v == found[k]);

    print("done.");
}
