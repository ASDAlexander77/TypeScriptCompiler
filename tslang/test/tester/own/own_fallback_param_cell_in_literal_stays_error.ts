// -mm=own --own-fallback=count still rejects: a parameter captured by a method of an object literal (the literal's capture
// box, not a closure's) and then assigned. The literal borrows its capture fields (`__own_borrowed_capture_fields`) and its
// box is emptied before the literal is kept, so counting the cell left a copy calling through a null cell (it crashed).
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const objs: { f: () => number }[] = [];
function inLiteral(c: S, i: number) {
    objs.push({ f: () => c.v[0] });
    c = new S(i + 4);
}
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        inLiteral(new S(i), i);
        total += objs.pop().f();
    }
    print(total);
}
