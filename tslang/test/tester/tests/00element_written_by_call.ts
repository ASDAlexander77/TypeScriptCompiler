// an element of a module's or a field's list written with a call's result, wherever an expression can stand (#2878)
const uf = [0, 0, 1, 2, 3];
const find = (x: number): number => (uf[x] === x ? x : (uf[x] = find(uf[x])));

class Holder { a: number[] = [1, 2]; }
const h = new Holder();
function next(i: number): number { return i & 7; }
function boom(i: number): number { if (i % 3 == 0) throw 1; return i; }

function branches(n: number): number {
    let r: number = 0;
    for (let i = 0; i < n; i++) {
        r += i > 5 ? (h.a[i & 1] = next(i)) : 1;
        if (i > 5 && (h.a[0] = next(i)) > 6) r += 10;
        if (i < 2 || (h.a[1] = next(i)) > 3) r += 100;
        const u: number | null = i > 5 ? null : 2;
        r += u ?? (h.a[0] = next(i));
        i > 7 && (h.a[1] = next(i));
        r += h.a[0] + h.a[1];
    }
    return r;
}

function loops(n: number): number {
    let r: number = 0;
    for (let i = 0; i < n; i++) {
        let k = 0;
        while ((h.a[0] = next(i)) > 2 && k < 3) k++;
        do { k++; } while ((h.a[1] = next(k)) < 5);
        for (let j = 0; (h.a[0] = next(j)) < 3; j += (h.a[1] = next(1))) r++;
        r += k + h.a[0] * h.a[1];
    }
    return r;
}

function throwing(n: number): number {
    let r: number = 0;
    for (let i = 0; i < n; i++) {
        try { r += i > 2 ? (h.a[0] = boom(i)) : 1; } catch (e) { r += 100; }
    }
    return r + h.a[0];
}

function main() {
    assert(find(4) == 0 && uf[4] == 0 && uf[3] == 0 && uf[2] == 0, "union-find");
    assert(branches(10) == 708, "branches");
    assert(loops(6) == 66, "loops");
    assert(throwing(8) == 226, "throwing");
    print("done.");
}
main();
