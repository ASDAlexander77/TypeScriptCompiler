// TSLANG 240: under -mm=own a value given to a call that may free it (`add` runs a stored callback) was refused or
// accepted by how the argument was written: `B.add(PAINT.a); B.add(PAINT.a)` compiled, `B.add(new Style())` and
// `B.add(st)` did not. Each now takes a reference of its own across the call (USER RULING 11-27, TSLANG 219). The
// accepted form freed `B` one release early: the call's result, `this` lent back with no count, was released too.

export type VFn = (x: number) => number[];

@final export class Style {
    fn0: Shared<VFn> | null = null;
    v = 1.0;
}

export function recipe(v: number): Style {
    const s = new Style();
    s.v = v;
    return s;
}

@final export class Paints {
    get a(): Style {
        return recipe(2.0);
    }
}

export const PAINT: Paints = new Paints();

@final export class Bucket {
    out: number[] = [];
    tag = 7;

    add(s: Style): this {
        const f = s.fn0;
        if (f) {
            const r = f.value(1.0);
            this.out.push(r.length);
        }

        this.out.push(s.v);
        return this;
    }
}

@final export class Loco {
    B = new Bucket();

    m1(): void {
        const B = this.B;
        B.add(PAINT.a);
        B.add(PAINT.a);
    }

    m1b(): void {
        const B = this.B;
        B.add(PAINT.a);
    }

    m3(): void {
        const B = this.B;
        B.add(new Style());
    }

    m5(): void {
        const B = this.B;
        const st = PAINT.a;
        B.add(st);
    }

    m7(): void {
        const B = this.B;
        const st = new Style();
        B.add(st);
        B.add(st);
    }
}

function main() {
    const l = new Loco();
    const keep: Bucket[] = [];
    for (let i = 0; i < 3; i++) {
        l.m1();
        l.m1b();
        l.m3();
        l.m5();
        l.m7();
        for (let k = 0; k < 10; k++) {
            const b = new Bucket();
            b.tag = 99;
            b.out.push(-1.0);
            keep.push(b);
        }
    }

    let s = 0.0;
    for (const v of l.B.out) {
        s += v;
    }

    print(l.B.tag, l.B.out.length, s, keep.length);
    assert(l.B.tag == 7 && l.B.out.length == 21 && s == 33 && keep.length == 30);
    print("done.");
}
