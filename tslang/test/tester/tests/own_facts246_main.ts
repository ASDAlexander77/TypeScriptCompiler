// own-facts-246.cmake (TSLANG 246): compiled with --own-facts=own_facts246_lib.obj.
import { surf, Part, Ter, crossZ, V, VHolder, libX } from "./own_facts246_lib";

@final
class Chair {
    parts: Part[] = [];
    add(p: Part): void {
        this.parts.push(p);
    }
}

@final
class Back {
    k: number = 2.0;
    pt(x: number): number {
        return x * this.k;
    }
}

// surf's result is fresh though surf may destroy anything: the chair can take it
function build(out: Chair): number {
    const B = new Back();
    for (let f = 0; f < 2; f++) {
        const front = f === 0;
        const part = surf((u: number, v: number): number[] => [B.pt(u), v], 2,
            (x: number, y: number, z: number): number[] => [front ? 1.0 : -1.0]);
        out.add(part);
    }
    return B.pt(1.0);
}

// near's result is read through Ter's lists; work overwrites other int[] places
function sum(t: Ter, n: int): int {
    let s = 0;
    for (const i of t.near(n)) {
        t.work(i);
        s += i;
    }
    return s;
}

// the library's declarations of the same result type, one of a function it does not export (`cross`), each returning
// a value its caller owns: a call through a value still hands back a reference of its own
@final
class Style {
    vals: number[] = [1.0, 2.0];
    @lends("this")
    color(): number[] {
        return this.vals;
    }
}

export function viaValue(fn: (a: number, b: number) => number[]): number {
    let s = 0.0;
    for (let i = 0; i < 2; i++) {
        const q = fn(i, 2.0);
        s += q[0] + q[1];
    }
    return s;
}

function main() {
    const c = new Chair();
    const k = build(c);
    const s = sum(new Ter(), 4);
    const st = new Style();
    const w = viaValue((a: number, b: number): number[] => [a + st.color()[0], b]);
    const z = crossZ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    const h = new VHolder();
    const missing = libX(h);
    h.v = new V(7.0);
    const here = h.v ? h.v.x : -1.0;
    print(c.parts.length, c.parts[0].p.length, k, s, w, z, missing, here, libX(h));
    print("done.");
}
