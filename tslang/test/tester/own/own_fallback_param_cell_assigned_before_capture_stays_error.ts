// -mm=own --own-fallback=count still rejects (#1366): a captured parameter assigned before the closure captures it, given
// a value read out of a field of a local record (`p11 = k12.arr[0]`). Before the capture the assignment is a parameter's
// plain store - no retain of the value, no release of the caller's - so the counted cell freed the element twice (it crashed).
class N { x: number; constructor(x: number) { this.x = x; } }
class K { arr: N[] = [new N(2), new N(3)]; }
function f9(p11: N): number {
    const k12 = new K();
    p11 = k12.arr[0];
    const c16 = (): number => p11.x;
    return c16();
}
function main() {
    let s = 0;
    for (let i = 0; i < 10; i++) { const g = new N(i); s += f9(g) + g.x; }
    print(s);
}
