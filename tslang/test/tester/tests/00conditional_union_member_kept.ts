// -mm=rc (#2569): a conditional whose branches make unions of different layouts (`c ? 5 : d ? "s" : e ? new P() :
// null`): the outer union is made of the inner one member by member, and the inner result - a temporary of the
// branch - was given back before the outer one was retained. The object was freed while the result held it: a
// crash on Linux (Windows' heap leaves a freed block readable). The same for a string, an array and a field read.
class P {
    n = 4;
}

class Q {
    p = new P();
    t = "q";
}

function mk(i: number): string {
    return "t" + i;
}

function box(i: number): any {
    return i == 0 ? 5 : i == 1 ? "s" : i == 2 ? new P() : null;
}

function text(i: number): any {
    return i == 0 ? 5 : i == 1 ? mk(i) : i == 2 ? mk(i) + "!" : null;
}

function list(i: number): any {
    return i == 0 ? 5 : i == 1 ? "s" : i == 2 ? [mk(i), mk(i + 1)] : null;
}

function field(i: number, q: Q): any {
    return i == 0 ? 5 : i == 1 ? "s" : i == 2 ? q.p : null;
}

function wide(i: number): number | string | P | null {
    return i == 0 ? 5 : i == 1 ? mk(i) : i == 2 ? new P() : null;
}

function main() {
    let s = "";
    const q = new Q();
    for (let r = 0; r < 3; r++) {
        for (let i = 0; i < 4; i++) {
            const a = box(i);
            if (i == 2) s += (<P>a).n;
            const b = text(i);
            if (i == 1 || i == 2) s += <string>b;
            const c = list(i);
            if (i == 2) s += (<string[]>c)[1];
            const d = field(i, q);
            if (i == 2) s += (<P>d).n;
            const w = wide(i);
            if (typeof w === "string") s += w;
            else if (typeof w !== "number" && w !== null) s += w.n;
        }
    }

    assert(s == "t1t14t2!t344t1t14t2!t344t1t14t2!t344", "what the branches made");
    assert(q.p.n == 4 && q.t == "q", "the object a field was read from");

    print("done.");
}
