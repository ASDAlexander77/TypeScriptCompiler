// -mm=own --own-fallback=count: a `let` walking a list from a field (`let c = l.head`, a `let` that only borrows,
// TSLANG 56), the node it just left cut off behind it (`p.next = null`, by a call too) or the head field cleared while
// it walks, is counted with its group (countWalkingLets), as one walking from a local is: rc's ops kept. Looped with
// large nodes, so a wrong count frees a node still walked, or leaks the list.
class Node { next: Node | null = null; pad: number[] = []; constructor(public v: number) { for (let k = 0; k < 300; k++) this.pad.push(k); } }
class List { head: Node | null = null; }
@noinline function cutNext(n: Node) { n.next = null; }
function mk(k: number): Node | null { if (k > 10) return null; const n = new Node(k); n.next = mk(k + 1); return n; }
function cut(l: List) { let s = 0; let c = l.head; while (c) { const p = c; c = c.next; p.next = null; if (c) s += c.v; } return s; }
function cutByCall(l: List) { let s = 0; let c = l.head; while (c) { const p = c; c = c.next; cutNext(p); if (c) s += c.v + c.pad.length; } return s; }
function headCleared(l: List) { let s = 0; let c = l.head; while (c) { c = c.next; l.head = null; if (c) s += c.v; } return s; }
function main() {
    let t = 0;
    for (let i = 0; i < 10000; i++) {
        const a = new List(); a.head = mk(1); t += cut(a);
        const b = new List(); b.head = mk(1); t += cutByCall(b);
        const c = new List(); c.head = mk(1); t += headCleared(c);
    }
    print(t);
}
