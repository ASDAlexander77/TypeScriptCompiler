// The library side of own-facts-246.cmake (TSLANG 246): what its object says of its functions, read by
// own_facts246_main.ts with --own-facts.
export type UVFn = (u: number, v: number) => number[];
export type PFn = (x: number, y: number, z: number) => number[];

@final
export class Part {
    p: number[] = [];
    vert(x: number): void {
        this.p.push(x);
    }
}

// calls its callbacks, so it may destroy anything; still its result is its caller's
export function surfRaw(fn: UVFn, n: int): Part {
    const part = new Part();
    for (let i = 0; i < n; i++) {
        const r = fn(i / n, 0.5);
        part.vert(r[0]);
    }
    return part;
}

export function orient(part: Part, hint: PFn): void {
    const h = hint(part.p[0], 0.0, 0.0);
    part.vert(h[0]);
}

export function surf(fn: UVFn, n: int, hint: PFn): Part {
    const part = surfRaw(fn, n);
    orient(part, hint);
    return part;
}

// not exported: its declaration reaches the importer all the same
function cross(a: number[], b: number[]): number[] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function crossZ(a: number[], b: number[]): number {
    return cross(a, b)[2];
}

// a slot table that regrows its keys (an int[] field reassigned, as a Map's buckets are), and an int[] field
// reassigned: each overwrites places holding an int[], not those near's result is read through
@final
export class Slots {
    keys: int[] = [];
    vals: int[] = [];

    get(k: int): int {
        for (let i = 0; i < this.keys.length; i++) {
            if (this.keys[i] == k) {
                return this.vals[i];
            }
        }
        return -1;
    }

    set(k: int, v: int): void {
        const grown: int[] = [];
        for (const key of this.keys) {
            grown.push(key);
        }
        grown.push(k);
        this.keys = grown;
        this.vals.push(v);
    }
}

@final
export class Ter {
    private slots = new Slots();
    private lists: int[][] = [];
    bag: int[] = [];

    @lends("this")
    near(n: int): int[] {
        const slot = this.slots.get(n);
        if (slot >= 0) {
            return this.lists[slot];
        }
        const list: int[] = [];
        for (let i = 0; i < n; i++) {
            list.push(i);
        }
        this.slots.set(n, this.lists.length);
        this.lists.push(list);
        return this.lists[this.lists.length - 1];
    }

    work(k: int): void {
        const order: int[] = [k, k + 1];
        this.bag = order;
        this.slots.set(1000 + k, -1);
    }
}

// a @value class, tested for null on both sides: each module makes its own `V..missing`
@value
export class V {
    constructor(public readonly x: number) {}
}

export class VHolder {
    v: V | null = null;
}

export function libX(h: VHolder): number {
    return h.v ? h.v.x : -1.0;
}
