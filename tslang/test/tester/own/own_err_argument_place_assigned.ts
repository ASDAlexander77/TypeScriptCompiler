// -mm=own: `n.items[0]` is lent to `checkItem`, and a later argument gives `n` a new value before the call takes it,
// which frees the element: plain own refuses. With --own-fallback=count the read is counted, as under rc: rc's retain
// right after the read holds the element across the call, and its release after the call gives it back.
class V { constructor(public x: number) {} }
class N { items: V[]; constructor(x: number) { this.items = [new V(x + 100)]; } }
@noinline function mk(x: number) { return new N(x); }
@noinline function checkItem(item: V, z: number, x: number) { return item.x == x; }
function main() {
    let n = mk(1);
    print(checkItem(n.items[0], (n = mk(2), 0), 101));
}
