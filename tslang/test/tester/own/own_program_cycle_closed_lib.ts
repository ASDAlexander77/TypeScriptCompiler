// Imported by own_program_cycle_closed_main.ts, and imports it back: with an import cycle the program is not
// closed, so 'describe' keeps its count (plan own-whole-program-facts Task 4, Review Focus).
import { tag } from "./own_program_cycle_closed_main";
export class Inner { constructor(public x: number) {} }
export class Outer {
    inner: Inner = new Inner(3);
    w: number = 2;
    area(): number { return this.w * 2; }
    describe(): number { const i = this.inner; const a = this.area(); return i.x + a + tag.length; }
}
