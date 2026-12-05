// A library for own_facts246_virtual_main.ts (TSLANG 246): a class whose method returns a value its caller owns,
// called from another module through the vtable.
export class Shape {
    p: number[] = [];
    mirror(): Shape { const r = new Shape(); for (const v of this.p) r.p.push(-v); return r; }
    // (a member name the default library's JsonValue has too, which lends its result)
    at(x: number): Shape { const r = new Shape(); for (const v of this.p) r.p.push(v + x); return r; }
}

export function shapeOf(n: int): Shape { const r = new Shape(); r.p.push(n); return r; }

export class Paint {
    c: number[] = [];
    fn: Shared<(x: number) => number[]> | null = null;
    @keeps("f")
    withFn(ch: int, f: (x: number) => number[]): Paint { const s = new Paint(); s.c.push(f(ch)[0]); s.fn = new Shared(f); return s; }
}

export class Sink {
    out: number[] = [];
    add(shape: Shape, paint: Paint): void { if (this.out.length < 4) for (const v of shape.p) this.out.push(v + paint.c.length); }
}
