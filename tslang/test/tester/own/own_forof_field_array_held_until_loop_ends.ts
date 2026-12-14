// -mm=own (#1414): the array a for-of reads out of an object is held by the loop, until the loop ends - not to the end
// of the block around it (a conditional move of the owner after the loop, or in the body before a `break`, is still
// accepted) - and a local given the object by a store the call cannot run after (`t = k` after the loop) does not
// make the call reach the borrow.
class N { v: number[]; constructor(i: number) { this.v = []; for (let j = 0; j < 16; j++) this.v.push(i); } }
class K {
    arr: N[] = [new N(1), new N(2)];
    replace(i: number): number { this.arr = [new N(i)]; return 1; }
}
function condMoveAfter(r: number): number {
    let s: number = 0;
    let k = new K();
    let t = new K();
    for (const x of k.arr) { s += x.v[1]; }
    if (r < 0) t = k;
    return s + t.arr.length;
}
function moveInBodyBreak(r: number): number {
    let s: number = 0;
    let k = new K();
    let keep: K[] = [];
    for (const x of k.arr) { s += x.v[1]; if (r > 2) { keep.push(k); break; } }
    return s + keep.length;
}
function storedAfterLoop(r: number): number {
    let s: number = 0;
    let k = new K();
    let t = new K();
    for (const x of k.arr) { s += x.v[1]; s += t.replace(5); s += x.v[2]; }
    t = k;
    return s + t.arr.length;
}
function storedAfterNoLoop(r: number): number {
    let s: number = 0;
    let k = new K();
    let t = new K();
    const x = k.arr[0];
    s += x.v[1]; s += t.replace(5); s += x.v[2];
    t = k;
    return s + t.arr.length;
}
function labeled(r: number): number {
    let s: number = 0;
    const k = new K();
    outer: for (const x of k.arr) {
        for (let j = 0; j < 4; j++) {
            if (j == r % 3) continue outer;
            if (x.v[0] == 2 && j == 2) break outer;
            s += x.v[j];
        }
    }
    return s;
}
function main() {
    let total: number = 0;
    for (let r = 0; r < 2000; r++) {
        total += condMoveAfter(r) + moveInBodyBreak(r % 5) + storedAfterLoop(r) + storedAfterNoLoop(r) + labeled(r);
    }
    print(total);
}
