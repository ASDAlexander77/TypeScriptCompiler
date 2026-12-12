// -mm=own --own-fallback=count: an element read through a local (`n.items[0]`) lent to a call whose later argument gives
// the local a new value - the read is counted, as under rc, from right after it to the call. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class N { items: V[]; constructor(x: number) { this.items = [new V(x + 100)]; } }
@noinline function mk(x: number) { return new N(x); }
@noinline function checkItem(item: V, z: number, x: number) { return item.x + item.a.length - x; }
function round(i: number): number {
    let n = mk(i);
    return checkItem(n.items[0], (n = mk(i + 1), 0), 100) + n.items[0].x;
}
function main() {
    let t = 0;
    for (let i = 0; i < 30000; i++) { t += round(i); }
    print(t);
}
