// -mm=own --own-fallback=count still rejects (#1359): an object literal whose method captures a parameter, kept (pushed to
// a global array). The literal's capture box borrows the parameter and is emptied at the literal's end; counting the method
// value read out of the literal kept the literal alive past that, and calling the method read through a null cell (it
// crashed). Plain own's error stays: "a value that borrows a field cannot be stored, returned or captured".
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const objs: { f: () => number }[] = [];
function inLiteral(c: S) {
    objs.push({ f: () => c.v[0] });
}
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        inLiteral(new S(i));
        total += objs.pop().f();
    }
    print(total);
}
