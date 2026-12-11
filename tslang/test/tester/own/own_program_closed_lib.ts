// Imported by own_program_closed_main.ts, which does not extend 'Outer': in that program no module
// overrides 'area', so 'describe' keeps 'i' a borrow across 'this.area()' without @final (Task 4).
export class Inner { constructor(public x: number) {} }
export class Outer {
    inner: Inner = new Inner(3);
    w: number = 2;
    area(): number { return this.w * 2; }
    describe(): number { const i = this.inner; const a = this.area(); return i.x + a; }
}
