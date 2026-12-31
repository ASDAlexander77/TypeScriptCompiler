// #2846: a text read into a `const`, its place given another, the `const` used after
class C {
    a = "a" + 1;
    b = "b" + 1;
    swap() { const t = this.a; this.a = this.b; this.b = t; }
}

function swap(a: string[], i: number, j: number) { const t = a[i]; a[i] = a[j]; a[j] = t; }
function swapGiving(a: string[], i: number, j: number): string { const t = a[i]; a[i] = a[j]; a[j] = t; return t; }
function replace(a: string[], i: number): string { const t = a[i]; a[i] = "n" + i; return t; }
function twice(a: string[], i: number) { const t = a[i]; a[i] = "n" + i; a.push(t, t); }
function onOneWay(a: string[], i: number, j: number) { const t = a[i]; a[i] = a[j]; if (i > 0) a[j] = t; else a[j] = t + t; }
function firstOr(a: string[], k: boolean): string { const t = a[0]; if (k) return t; a[0] = "x" + 1; return a[0]; }

function reverse(a: string[]) {
    let i = 0, j = a.length - 1;
    while (i < j) { const t = a[i]; a[i++] = a[j]; a[j--] = t; }
}

function sort(a: string[]) {
    for (let i = 0; i < a.length; i++)
        for (let j = 0; j + 1 < a.length; j++)
            if (a[j] > a[j + 1]) { const t = a[j]; a[j] = a[j + 1]; a[j + 1] = t; }
}

function is(a: string[], x: string, y: string, z: string): boolean { return a[0] == x && a[1] == y && a[2] == z; }

function main() {
    const s = ["c" + 1, "a" + 1, "b" + 1];
    swap(s, 0, 2);
    assert(is(s, "b1", "a1", "c1"), "swap");
    swap(s, 1, 1);
    assert(is(s, "b1", "a1", "c1"), "swap with itself");
    assert(swapGiving(s, 0, 1) == "b1" && is(s, "a1", "b1", "c1"), "swap and return");
    reverse(s);
    assert(is(s, "c1", "b1", "a1"), "reverse");
    sort(s);
    assert(is(s, "a1", "b1", "c1"), "sort");
    assert(replace(s, 1) == "b1" && is(s, "a1", "n1", "c1"), "replace");
    twice(s, 0);
    assert(is(s, "n0", "n1", "c1") && s.length == 5 && s[3] == "a1" && s[4] == "a1", "pushed twice");
    onOneWay(s, 1, 2);
    assert(is(s, "n0", "c1", "n1"), "stored on one way");
    assert(firstOr(s, true) == "n0" && firstOr(s, false) == "x1" && s[0] == "x1", "returned before");

    const c = new C();
    c.swap();
    assert(c.a == "b1" && c.b == "a1", "fields");
    const l = [{ k: "z" + 1 }, { k: "y" + 1 }];
    const t = l[0].k; l[0].k = l[1].k; l[1].k = t;
    assert(l[0].k == "y1" && l[1].k == "z1", "fields of elements");
    print("done.");
}
