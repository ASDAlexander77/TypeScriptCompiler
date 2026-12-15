// gpuMap and gpuFold whose function returns class objects (#1448): the results are objects of the class, made on the
// CPU, the GPU's values copied into their fields. Each result is checked against the same function run on the CPU.
class Vec {
    constructor(public x: number, public y: number) {}
    len2(): number { return this.x * this.x + this.y * this.y; }
    toString() { return `(${this.x}, ${this.y})`; }
}

class Base {
    constructor(public id: int) {}
    kind(): string { return "base"; }
    weight(): number { return this.id; }
}

class Body extends Base {
    pair: [number, number] = [0, 0];
    constructor(id: int, public mass: number) { super(id); this.pair = [mass, mass * 2]; }
    kind(): string { return "body"; }
    weight(): number { return this.mass * 10 + this.id; }
}

class Acc {
    constructor(public sum: number, public count: int, public max: number) {}
}

// a combine picking one of its values: -mm=own cannot return one of two borrowed values merged by `?:`, so
// each makes a new object of the one picked's fields (in every model)
function fartherOf(a: Vec, b: Vec): Vec {
    const k = a.len2() >= b.len2();
    return new Vec(k ? a.x : b.x, k ? a.y : b.y);
}

function heavierOf(a: Body, b: Body): Body {
    const k = a.pair[1] >= b.pair[1];
    return new Body(k ? a.id : b.id, k ? a.mass : b.mass);
}

function check(name: string, ok: boolean) {
    if (!ok) { print("FAIL", name); throw new Error(name); }
}

function main() {
    const xs: number[] = [];
    for (let i = 0; i < 1000; i++) xs.push(i * 0.5);

    // a map to objects, with the index
    const vs = gpuMap(xs, (x: number, i: int) => new Vec(x, i));
    check("map length", vs.length == xs.length);
    for (let i = 0; i < xs.length; i++) check("map " + i, vs[i].x == xs[i] && vs[i].y == i);
    // the objects are the class's: its methods, its vtable
    check("method", vs[7].len2() == 3.5 * 3.5 + 49);
    check("instanceof", vs[3] instanceof Vec);
    print("map", vs[999].toString(), vs[10].len2());

    // a subclass's own and inherited fields, a tuple field, virtual calls on the results
    const bodies = gpuMap(xs, (x: number, i: int) => new Body(i, x + 1));
    for (let i = 0; i < xs.length; i++) {
        const b = bodies[i];
        check("body " + i, b.id == i && b.mass == xs[i] + 1 && b.pair[0] == b.mass && b.pair[1] == b.mass * 2);
    }
    const asBase: Base = bodies[5];
    check("virtual", asBase.kind() == "body" && asBase.weight() == bodies[5].mass * 10 + 5);
    print("bodies", bodies[999].id, bodies[999].mass, bodies[999].pair[1], asBase.kind());

    // a map of class objects to class objects
    const scaled = gpuMap(vs, (v: Vec) => new Vec(v.x * 2, v.y + 1));
    for (let i = 0; i < vs.length; i++) check("scaled " + i, scaled[i].x == vs[i].x * 2 && scaled[i].y == vs[i].y + 1);
    // the function giving back its argument: a copy of it
    const same = gpuMap(vs, (v: Vec) => v);
    check("same", same[4].x == vs[4].x && same[4].y == vs[4].y);
    same[4].x = 100;
    check("same is a copy", vs[4].x == 2);

    // chains: maps before a class map, a filter before it, a class map before a number map
    const chained = gpuMap(gpuMap(xs, (x: number) => x * 3), (y: number) => new Vec(y, -y));
    for (let i = 0; i < xs.length; i++) check("chained " + i, chained[i].x == xs[i] * 3 && chained[i].y == -xs[i] * 3);
    const kept = gpuMap(gpuFilter(xs, (x: number) => x > 400), (x: number) => new Vec(x, 1));
    let expected = 0;
    for (const x of xs) if (x > 400) expected++;
    check("filtered length", kept.length == expected);
    check("filtered", kept[0].x == 400.5 && kept[kept.length - 1].x == 499.5);
    const lens = gpuMap(gpuMap(xs, (x: number) => new Vec(x, 1)), (v: Vec) => v.x + v.y);
    for (let i = 0; i < xs.length; i++) check("lens " + i, lens[i] == xs[i] + 1);
    print("chains", chained[999].y, kept.length, lens[999]);

    // none
    const empty: number[] = [];
    check("empty", gpuMap(empty, (x: number) => new Vec(x, x)).length == 0);

    // a fold to an object, and one whose combine gives back one of its arguments
    const acc = gpuFold((i: int) => new Acc(xs[i], 1, xs[i]), xs.length,
                        (a: Acc, b: Acc) => new Acc(a.sum + b.sum, a.count + b.count, a.max > b.max ? a.max : b.max));
    let sum: number = 0;
    for (const x of xs) sum += x;
    check("fold", acc.sum == sum && acc.count == xs.length && acc.max == 499.5);
    const far = gpuFold((i: int) => new Vec(xs[i], 1), xs.length,
                        (a: Vec, b: Vec) => fartherOf(a, b));
    check("fold pick", far.x == 499.5 && far.y == 1);
    const one = gpuFold((i: int) => new Vec(i, 2), 1, (a: Vec, b: Vec) => a);
    check("fold one", one.x == 0 && one.y == 2);
    print("fold", acc.sum, acc.count, acc.max, far.toString(), one.toString());

    // folds of more indices than threads (each thread folds a run in a loop), and of a subclass's fields
    const many: number[] = [];
    for (let i = 0; i < 300001; i++) many.push((i % 1000) * 0.5 + (i == 123457 ? 1000 : 0));
    let manySum: number = 0;
    for (const x of many) manySum += x;
    const big = gpuFold((i: int) => new Acc(many[i], 1, many[i]), many.length,
                        (a: Acc, b: Acc) => new Acc(a.sum + b.sum, a.count + b.count, a.max > b.max ? a.max : b.max));
    check("big fold", big.sum == manySum && big.count == many.length && big.max == 1228.5);
    const bigFar = gpuFold((i: int) => new Vec(many[i], 1), many.length, (a: Vec, b: Vec) => fartherOf(a, b));
    check("big fold pick", bigFar.x == 1228.5 && bigFar.y == 1);
    const heavy = gpuFold((i: int) => new Body(i, xs[i]), xs.length,
                          (a: Body, b: Body) => heavierOf(a, b));
    check("fold subclass", heavy.id == 999 && heavy.mass == 499.5 && heavy.pair[1] == 999 && heavy.kind() == "body");
    print("big fold", big.sum, big.count, big.max, bigFar.x, heavy.id);

    // in a batch of the caller's: the fields are the CPU's when it ends
    let inBatch: Vec[] = [];
    gpuBatch(() => {
        inBatch = gpuMap(xs, (x: number) => new Vec(x, x));
    });
    check("batch", inBatch[999].x + inBatch[0].y == 499.5 && inBatch[3].y == 1.5);
    // a fold's value inside the batch: its fields come back with it
    let folded: number = -1;
    gpuBatch(() => {
        const f = gpuFold((i: int) => new Vec(xs[i], 2), xs.length, (a: Vec, b: Vec) => new Vec(a.x + b.x, a.y + b.y));
        folded = f.x + f.y;
    });
    check("fold in batch", folded == sum + 2 * xs.length);
    print("done");
}
