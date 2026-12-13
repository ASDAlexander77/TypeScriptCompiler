// -mm=own --own-fallback=count: a value moved into an object literal's field and used again after it is counted as
// rc counts it (the record keeps its own count, the const its own); looped, so a count too few or too many shows
class V {
    a: number[] = [];
    constructor(public x: number) { for (let i = 0; i < 300; i++) this.a.push(i); }
}
interface Ray { start: V; dir: V; }
class Keeper { rays: Ray[] = []; }
function keepRay(k: Keeper, r: Ray) { k.rays.push(r); }

// the same value in two records a callee keeps
function twoKept(n: number): number {
    const p = new V(n);
    const k = new Keeper();
    keepRay(k, { start: p, dir: new V(2) });
    keepRay(k, { start: p, dir: new V(3) });
    return k.rays.length + k.rays[1].start.x + p.x;
}

// a record returned, the const read after it is made
function returned(n: number): Ray {
    const p = new V(n);
    const r = { start: p, dir: new V(1) };
    const s = p.x + r.dir.x;
    r.dir.x = s;
    return r;
}

// a const of an inner block, a record of the outer one
function inner(n: number): number {
    let keep: Ray[] = [];
    {
        const p = new V(n);
        keep.push({ start: p, dir: p });
        keep.push({ start: new V(4), dir: p });
    }
    return keep[0].start.x + keep[1].dir.x;
}

// a store on one path only
function onePath(n: number): number {
    const p = new V(n);
    const k = new Keeper();
    if (n % 2 == 0) {
        keepRay(k, { start: p, dir: new V(5) });
    }
    return k.rays.length + p.x;
}

function boom(n: number) { if (n % 3 == 0) throw new V(-1); }

// a throw between the store and the next use
function thrown(n: number): number {
    const p = new V(n);
    const k = new Keeper();
    keepRay(k, { start: p, dir: new V(6) });
    keepRay(k, { start: p, dir: new V(7) });
    try {
        boom(n);
    } catch (e) {
        return p.x;
    }
    return k.rays.length + p.x;
}

function main() {
    let s = 0;
    for (let i = 0; i < 10000; i++) {
        s += twoKept(i) + returned(i).dir.x + inner(i) + onePath(i) + thrown(i);
    }
    print(s);
}
