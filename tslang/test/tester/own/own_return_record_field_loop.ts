// -mm=own: a field of a local record literal is returned as the record ends: the field moves out of
// it, and the record's release frees the rest; a `const` and a `let`, looped.
class C { x: number; constructor(x: number) { this.x = x; } }

function fromRecord(n: number) {
    const r = { n: n, items: [n, n + 1] };
    return r.items;
}

function fromLetRecord(n: number) {
    let r = { name: "r", c: new C(n) };
    r.name = "s";
    return r.c;
}

function main() {
    let s: number = 0;
    for (let i = 0; i < 10000; i++) {
        const a = fromRecord(i);
        a.push(i);
        s += a[0] + a[1] + a[2] + a.length;
        s += fromLetRecord(i).x;
    }
    print(s);
    print("done.");
}
