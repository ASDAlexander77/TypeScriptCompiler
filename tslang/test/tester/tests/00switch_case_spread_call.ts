// A `case` that makes an array of a spread and a call: the array is an owned local while the call runs, and its place is
// in front of the `switch`, as its release is behind it ("operand #0 does not dominate this use", rc and own)
function sum(a: number[]): number { let s = 0; for (const v of a) s += v; return s; }
function value(i: number): number { if (i > 8) throw "no"; return i; }

function returned(k: number, m: number[]): number {
    switch (k) {
        case 0: return m.length;
        case 1: return sum([...m, returned(0, m)]);
        case 2: return sum([...m, value(4), ...m]);
        default: return sum([...m, value(k)]);
    }
}

function fallsOn(k: number, m: number[]): number {
    let s = 0;
    switch (k) {
        case 1:
            s += sum([...m, value(1)]);
        case 2:
            for (let i = 0; i < 3; i++) s += sum([...m, value(i)]);
            break;
        case 3: {
            const kept = [...m, value(3)];
            s += kept.length;
            break;
        }
    }

    return s;
}

function joined(a: string[]): string { let s = ""; for (const v of a) s += v; return s; }

function texts(k: number, m: string[]): string {
    switch (k) {
        case 1: return joined([...m, "n" + value(k)]);
        case 2: return texts(1, [...m, texts(1, m)]);
    }

    return "none";
}

function main() {
    const m = [1, 2, 3];
    assert(returned(0, m) == 3 && returned(1, m) == 9 && returned(2, m) == 16 && returned(7, m) == 13, "returned");
    let caught = 0;
    for (let i = 0; i < 3; i++) {
        try { caught += returned(9, m); } catch (e) { caught += 100; }
    }

    assert(caught == 300, "thrown");
    assert(fallsOn(1, m) == 28 && fallsOn(2, m) == 21 && fallsOn(3, m) == 4 && fallsOn(4, m) == 0, "falls on");
    assert(texts(1, ["a" + 1]) == "a1n1" && texts(2, ["b" + 2]) == "b2b2n1n1" && texts(5, []) == "none", "texts");
    print("done.");
}
