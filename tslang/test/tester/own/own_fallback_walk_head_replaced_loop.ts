// -mm=own --own-fallback=count: a `let` walking a list that is cut (or whose head is replaced) while it is walked is
// counted with its group (countWalkingLets): rc's ops kept, no borrower made of it. Looped with large nodes, so a
// wrong count frees a node still walked, or leaks the list.
class Node { v: number[] = []; constructor(public value: number, public next: Node | undefined) { for (let k = 0; k < 500; k++) this.v.push(k); } }
function build(n: number) { let h: Node | undefined = undefined; for (let i = n; i > 0; i--) h = new Node(i, h); return h; }
function f(i: number) { let head: Node = build(8)!; let node: Node | undefined = head; let s = 0;
    while (node) { if (node.value == 3) { head = new Node(99, undefined); } s += node.value; node = node.next; } return s + head.value; }
function main() { let t = 0; for (let i = 0; i < 30000; i++) t += f(i); print(t); }
