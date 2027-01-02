// `o as Required<T>` is the same object: what is written through it is in `o` (#3121)
type T = { a: number, d?: number, s?: string, l?: number[] };

function direct() {
    const t: T = { a: 1, d: 3, s: "q" + 1, l: [1, 2] };
    (t as { a: number, d: number }).d = 9;
    (t as Required<T>).s = "w" + 2;
    (t as Required<T>).l.push(3);
    assert(t.d === 9 && t.s === "w2" && t.l!.length === 3);
}

function byVariable() {
    const t: T = { a: 1, d: 3, s: "q" + 1 };
    const y = t as Required<T>;
    y.a = 4;
    y.d += 2;
    y.d++;
    y.s = y.s + "!";
    y["s"] = y["s"] + y.s.length;
    assert(t.a === 4 && t.d === 6 && t.s === "q1!3");
    for (let i = 0; i < 3; i++) {
        y.s += i;
    }

    assert(t.s === "q1!3012" && y.s.length === 7);
}

function notThereBefore() {
    const t: T = { a: 1 };
    const y = t as { d: number, s: string };
    y.d = 4;
    y.s = "n" + 1;
    assert(t.d === 4 && t.s === "n1" && "d" in t && "s" in t);
}

// used itself it has the layout of its type: another object
function given(r: Required<T>) {
    return r.s + r.d;
}

function whole() {
    const t: T = { a: 1, d: 2, s: "x" + 1, l: [] };
    const y = t as Required<T>;
    assert(given(y) === "x12" && given(t as Required<T>) === "x12");
}

type U = { k: string, v?: string | number };

function ofUnion() {
    const t: U = { k: "a", v: 3 };
    const y = t as { k: string, v: string | number };
    y.v = "s" + 1;
    assert(t.v === "s1" && typeof y.v === "string");
    y.v = 4;
    assert(t.v === 4);
}

// the objects of a list of literals have the fields of all of them, `{ k; r?; w?; h? }`
function ofList() {
    const c = [{ k: "a", r: 3 }, { k: "b", w: 2, h: 1 }];
    const y = c[1] as { k: string, w: number, h: number };
    y.w = 9;
    y.h++;
    (c[0] as { k: string, r: number }).r = 1.5;
    assert(c[1].w === 9 && c[1].h === 2 && c[0].r === 1.5);
    for (const o of c) {
        if ("w" in o) {
            const w = o as { k: string, w: number };
            w.k = w.k + w.w;
        }
    }

    assert(c[0].k === "a" && c[1].k === "b9");
}

function main() {
    direct();
    byVariable();
    notThereBefore();
    whole();
    ofUnion();
    ofList();
    print("done.");
}
