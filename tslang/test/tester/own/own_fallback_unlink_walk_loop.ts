// -mm=own --own-fallback=count: a list unlinked node by node (`const nx = n.next; n.next = null; n = nx`), the walking
// `let` from a field. MLIRGen folds `nx`, so rc's count of it (its slot's, under rc) is not there and `n.next = null`
// would free what it holds: counted, rc's retain for `n = nx` moves to right after the read (readCountable,
// hoistCountedNamedReads). The cut made by a call too, and the head cleared while it walks. Looped with large nodes,
// so a wrong count frees a node still walked, or leaks the list.
class Node { next: Node | null = null; pad: number[] = []; constructor(public v: number) { for (let k = 0; k < 300; k++) this.pad.push(k); } }
class List { head: Node | null = null; }
@noinline function cutNext(n: Node) { n.next = null; }
function mk(k: number): Node | null { if (k > 10) return null; const n = new Node(k); n.next = mk(k + 1); return n; }
function unlink(l: List) { let s = 0; let n = l.head; while (n) { const nx = n.next; n.next = null; n = nx; if (n) s += n.v; } return s; }
function unlinkByCall(l: List) { let s = 0; let n = l.head; while (n) { const nx = n.next; cutNext(n); n = nx; if (n) s += n.v + n.pad.length; } return s; }
function unlinkHeadCleared(l: List) { let s = 0; let n = l.head; while (n) { const nx = n.next; n.next = null; l.head = null; n = nx; if (n) s += n.v; } return s; }
function main() {
    let t = 0;
    for (let i = 0; i < 10000; i++) {
        const a = new List(); a.head = mk(1); t += unlink(a);
        const b = new List(); b.head = mk(1); t += unlinkByCall(b);
        const c = new List(); c.head = mk(1); t += unlinkHeadCleared(c);
    }
    print(t);
}
