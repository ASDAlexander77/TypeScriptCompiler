// @strict-null false
// `f` is a field of `v`, `v` moves into `b` on one path only, and `f` is read after the paths join: `f` is counted, and
// `v` is emptied where it is moved (#2862; refused before).
class W {
    constructor(public x: number) {}
}

class V {
    constructor(public w: W) {}
}

function mkv(n: number) {
    return new V(new W(n));
}

function test(c: boolean) {
    let v = mkv(1);
    const f = v.w;
    let b: V = undefined;
    if (c) {
        b = v;
    }

    print(f.x);
    if (b != undefined) {
        print(b.w.x);
    }
}

// ...and read after what took `v` is gone
function popped(c: number) {
    const r: V[] = [], q: V[] = [];
    let v = mkv(c);
    const f = v.w;
    if (c == 1) { r.push(v); } else if (c == 2) { q.push(v); }
    q.length = 0;
    r.length = 0;
    print(f.x);
}

function main() {
    popped(1);
    popped(2);
    popped(3);
    test(true);
    test(false);
    print("done.");
}
