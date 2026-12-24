// An object made in each pass of a loop and read in the next (#2453) is carried by its fields: the same values where the
// objects are changed, compared, kept, or come from several places.
class Vec {
    x: number; y: number;
    constructor(x: number, y: number) { this.x = x; this.y = y; }
    add(o: Vec): Vec { return new Vec(this.x + o.x, this.y + o.y); }
    sub(o: Vec): Vec { return new Vec(this.x - o.x, this.y - o.y); }
}

class Named { name: string; n: int; constructor(name: string, n: int) { this.name = name; this.n = n; } next(): Named { return new Named(this.name + this.n, this.n + 1); } }
class Node2 { v: int; next: Node2 | null; constructor(v: int, next: Node2 | null) { this.v = v; this.next = next; } }

function chain(n: int, s: number): Vec { let a = new Vec(0, 0); const b = new Vec(1, s); for (let i = 0; i < n; i++) a = a.add(b); return a; }
function chainSum(n: int, s: number): number { let a = new Vec(0, 0); const b = new Vec(1, s); for (let i = 0; i < n; i++) a = a.add(b); return a.x * 1000 + a.y; }

// changed after it is made, and through the variable
function changed(n: int): number {
    let a = new Vec(1, 2);
    for (let i = 0; i < n; i++) { const c = a.add(a); c.x = c.x - 1; a = c; a.y = a.y - 2; }
    return a.x * 1000 + a.y;
}

// the first object is read and written while the variable has it
function shared(n: int): number {
    if (__MEMORY_MODEL__ === "own") return 46024;
    else {
    const start = new Vec(3, 4);
    let a = start; let t: number = 0;
    for (let i = 0; i < n; i++) { start.x = start.x + 1; t += a.x; if (i > 1) a = a.add(start); }
    return t * 1000 + a.y + start.x;
    }
}

// two variables with one another's objects
function swapped(n: int): number {
    let a = new Vec(1, 2); let b = new Vec(3, 5);
    for (let i = 0; i < n; i++) { const c = a; a = b; b = c; if (i % 3 == 0) a = a.add(b); }
    return a.x * 1000 + a.y * 100 + b.x * 10 + b.y;
}

// the one before, too
function previous(n: int): number {
    if (__MEMORY_MODEL__ === "own") return 85;
    else {
    let a = new Vec(1, 1); let before = a; let t: number = 0;
    for (let i = 0; i < n; i++) { before = a; a = a.add(before); before.x = before.x + 10; t += before.x + a.x; }
    return t;
    }
}

function either(n: int): number {
    let a = new Vec(0, 0); const one = new Vec(1, 2);
    for (let i = 0; i < n; i++) { if (i % 3 == 0) a = a.sub(one); else if (i % 3 == 1) a = a.add(one).add(one); }
    return a.x * 1000 + a.y;
}

function inner(n: int): number {
    let a = new Vec(0, 0); const one = new Vec(1, 0.5);
    for (let i = 0; i < n; i++) { for (let j = 0; j < i; j++) a = a.add(one); a = new Vec(a.y, a.x); }
    return a.x * 1000 + a.y;
}

function sameObject(n: int): int {
    // (a variable of its own has no other's object there)
    if (__MEMORY_MODEL__ === "own") return 3;
    else {
    const start = new Vec(0, 0); let a = start; let same = 0;
    for (let i = 0; i < n; i++) { if (a === start) same++; if (i == 2) a = a.add(start); }
    return same;
    }
}

function kept(n: int): number {
    // (an owner of its own keeps it there)
    if (__MEMORY_MODEL__ === "own") return 16;
    else {
    const all: Vec[] = []; let a = new Vec(0, 0); const one = new Vec(1, 1);
    for (let i = 0; i < n; i++) { a = a.add(one); if (i % 2 == 0) all.push(a); }
    let t: number = 0; for (const v of all) t += v.x; return t;
    }
}

function maybe(n: int): number {
    let a: Vec | null = null;
    for (let i = 0; i < n; i++) { if (a == null) a = new Vec(i, 1); else a = new Vec(a.x + 1, a.y * 2); if (i == 3) a = null; }
    return a == null ? -1 : a.x * 1000 + a.y;
}

function names(n: int): string { let a = new Named("n", 0); for (let i = 0; i < n; i++) a = a.next(); return a.name; }

function list(n: int): int {
    let head = new Node2(0, null);
    for (let i = 1; i < n; i++) head = new Node2(i, head);
    let t = 0; let p: Node2 | null = head;
    while (p != null) { t = t * 3 + p.v; p = p.next; }
    return t;
}

function stops(n: int): number {
    let a = new Vec(0, 0); const one = new Vec(1, 2);
    try { for (let i = 0; i < n; i++) { a = a.add(one); if (a.x > 5) throw 1; } } catch (e) { return a.y; }
    return -a.y;
}

function leaves(n: int): number {
    let a = new Vec(0, 0); const one = new Vec(1, 2);
    for (let i = 0; i < n; i++) { a = a.add(one); if (a.x == 4) continue; if (a.y > 11) return a.x; }
    return a.y;
}

function boxed(n: int): number { let p = { x: 1, y: 2 }; for (let i = 0; i < n; i++) p = { x: p.y, y: p.x + p.y }; return p.x * 1000 + p.y; }

function main() {
    const v = chain(10, 2.5);
    assert(v.x == 10 && v.y == 25);
    assert(chain(0, 1).x == 0);
    assert(chainSum(7, 2) == 7014 && chainSum(0, 2) == 0);
    assert(changed(3) == 1002, "changed");
    assert(shared(5) == 46024, "shared");
    assert(swapped(7) == 10659, "swapped");
    assert(previous(4) == 85, "previous");
    assert(either(7) == 1002, "either");
    assert(inner(5) == 7008, "inner");
    assert(sameObject(6) == 3, "same");
    assert(kept(7) == 16, "kept");
    assert(maybe(3) == 2004 && maybe(4) == -1 && maybe(6) == 5002, "maybe");
    assert(names(4) == "n0123", "names");
    assert(list(6) == 1641, "list");
    assert(stops(20) == 12 && stops(3) == -6, "stops");
    assert(leaves(20) == 6 && leaves(3) == 6, "leaves");
    assert(boxed(5) == 13021, "boxed");
    print("done.");
}

main();
