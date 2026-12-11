// Imported by own_program_extended_main.ts, which extends 'Outer' and overrides 'area' to replace 'inner':
// the borrow 'describe' holds across 'this.area()' stays counted (Task 4).
export class Inner { constructor(public x: number) {} }
export class Outer {
    inner: Inner = new Inner(3);
    w: number = 2;
    area(): number { return this.w * 2; }
    describe(): number { const i = this.inner; const a = this.area(); return i.x + a; }
}
