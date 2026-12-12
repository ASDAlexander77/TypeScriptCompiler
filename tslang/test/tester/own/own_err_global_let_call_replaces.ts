// -mm=own: `a` reads the global array `G` after a call to `reset`, which gives `G` a new array: plain own cannot prove
// the global keeps its value while `a` is used, so it refuses. With --own-fallback=count `a` is counted, as under rc:
// it holds the array it read until its last use.
class V { constructor(public x: number) {} }
let G: V[] = [new V(1)];
function reset(i: number) { G = [new V(i)]; }
function main() {
    reset(2);
    const a = G;
    print(a[0].x, G.length);
}
