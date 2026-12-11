// Imported by own_program_facts_main.ts: --emit=exe compiles it first and hands its facts on ('width'
// frees nothing), so the program's borrow across the call needs no count (plan own-whole-program-facts Task 2).
export class Inner { constructor(public x: number) {} }
@final
export class Outer {
    inner: Inner = new Inner(3);
    w: number = 2;
}
export function width(o: Outer): number { return o.w; }
