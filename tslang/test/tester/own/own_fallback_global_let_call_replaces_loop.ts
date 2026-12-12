// -mm=own --own-fallback=count: a local reading a global array (`const a = G`) after a call that gives the global a new
// array - counted, as under rc: it holds the array it read until its last use, then gives its count back. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
let G: V[] = [new V(1)];
function reset(i: number) { G = [new V(i)]; }
function round(i: number): number {
    reset(i);
    const a = G;
    return a[0].x + a[0].a.length;
}
function main() {
    let t = 0;
    for (let i = 0; i < 30000; i++) { t += round(i); }
    print(t);
}
