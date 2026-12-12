// -mm=own --own-fallback=count still rejects: the `let` given a lent result in the `try` is read by the `finally` an
// exception leaves the function through. Under own that handler's use may move it, and UnwindReleasePass gives back
// none of the `let`'s counts there (unwindHandlersGiveBack): counted, each throw would leak what it holds.
class Node { constructor(public x: number) {} }
class H { f: Node = new Node(1); g: Node | null = new Node(2); arr: Node[] = []; }
function nn(n: Node | null): Node { return n!; }
function id(n: Node): Node { return n; }
@noinline function boom(r: number): Node { if (r % 7 == 0) throw r; return new Node(r); }
function once(r: number): number {
    let s: number = 0;
    const h = new H();
    let e = id(h.f);
    try {
        e = nn(h.g);
        h.arr.push(e);
        boom(r);
    } finally {
        s += e.x;
    }
    h.g = null;
    return s + e.x;
}
function main() { let sum = 0; for (let r = 1; r < 3; r++) sum += once(r); print(sum); }
