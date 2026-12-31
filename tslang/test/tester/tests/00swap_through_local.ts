// `const t = p; p = q; q = t;` of two elements or fields is an exchange, as `[p, q] = [q, p]` is (#2859, refused by -mm=own)
class P { next: P | null = null; constructor(public v: number) {} }
type Q = { v: number };
class Pair { constructor(public a: P, public b: P) {} }

function reverse(a: P[]) {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) { const t = a[i]; a[i] = a[j]; a[j] = t; }
}

function sort(a: Q[]) {
    for (let i = 0; i < a.length; i++)
        for (let j = 0; j + 1 < a.length - i; j++)
            if (a[j].v > a[j + 1].v) { let tmp: Q = a[j]; a[j] = a[j + 1]; a[j + 1] = tmp; }
}

// the heap of a priority queue
class Heap {
    h: Q[] = [];
    push(v: number) {
        this.h.push({ v });
        let i = this.h.length - 1;
        while (i > 0) {
            const q = (i - 1) >> 1;
            if (this.h[q].v <= this.h[i].v) break;
            const t = this.h[q];
            this.h[q] = this.h[i];
            this.h[i] = t;
            i = q;
        }
    }
}

// what is swapped with itself stays, numbers and texts are swapped too
function plain() {
    const n = [1, 2, 3];
    { const t = n[0]; n[0] = n[2]; n[2] = t; }
    assert(n[0] == 3 && n[1] == 2 && n[2] == 1);

    const s = ["a" + 1, "b" + 2];
    { const t = s[0]; s[0] = s[1]; s[1] = t; }
    assert(s[0] == "b2" && s[1] == "a1");

    const p = [new P(1), new P(2)];
    const i = 1;
    { const t = p[i]; p[i] = p[1]; p[1] = t; }
    assert(p[0].v == 1 && p[1].v == 2);
}

// no exchange: the first store changes which element the second place is
function moving() {
    const a = [1, 0, 5];
    const t = a[0]; a[0] = a[a[1]]; a[a[1]] = t;
    assert(a[0] == 1 && a[1] == 0 && a[2] == 5);

    const b = [2, 0, 5];
    const u = b[1]; b[1] = b[b[1]]; b[b[1]] = u;
    assert(b[0] == 2 && b[1] == 2 && b[2] == 0);
}

// nor here: the local is read after it
function readAfter() {
    const s = ["a" + 1, "b" + 2];
    const t = s[0]; s[0] = s[1]; s[1] = t;
    assert(t == "a1" && s[0] == "b2" && s[1] == "a1");
}

function main() {
    for (let k = 0; k < 20; k++) {
        const a = [new P(1), new P(2), new P(3), new P(4), new P(5)];
        reverse(a);
        assert(a[0].v == 5 && a[1].v == 4 && a[2].v == 3 && a[4].v == 1);

        const q: Q[] = [{ v: 3 }, { v: 1 }, { v: 5 }, { v: 2 }, { v: 4 }];
        sort(q);
        for (let i = 0; i < 5; i++) assert(q[i].v == i + 1);

        const h = new Heap();
        for (const v of [5, 3, 8, 1, 9, 2]) h.push(v);
        assert(h.h[0].v == 1 && h.h.length == 6);

        const p = new Pair(new P(1), new P(2));
        { const t = p.a; p.a = p.b; p.b = t; }
        assert(p.a.v == 2 && p.b.v == 1);

        plain(); moving(); readAfter();
    }

    print("done.");
}
