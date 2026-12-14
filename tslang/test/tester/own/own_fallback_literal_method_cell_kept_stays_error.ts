// -mm=own --own-fallback=count still rejects (#1359): an object literal whose method assigns a captured `let` (its cell),
// kept (pushed to a global array). The literal's box borrows the cell, emptied at the literal's end; counting the method
// value kept the literal past that, and the method read through a null cell (it crashed). Plain own's error stays.
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const objs: { f: () => number }[] = [];
function st(x: number) { let n = x; objs.push({ f: () => { n++; return n; } }); }
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        st(i); total += objs.pop().f();
    }
    print(total);
}
