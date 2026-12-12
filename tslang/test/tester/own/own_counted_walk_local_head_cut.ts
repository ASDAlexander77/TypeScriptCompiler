// -mm=own: a walk from a local head, the list cut through the head while the walk still reads it: counted, with a
// warning (USER RULINGS 11-27, 12-10), printing what gc does. Was own_err_walk_local_head_cut: refused (#1292).
class Node { constructor(public value: number, public next: Node | undefined) {} }
function f() {
    let head: Node = new Node(1, new Node(2, new Node(3, undefined))); let node: Node | undefined = head;
    while (node) { if (node.value == 2) head.next = undefined; print(node.value); node = node.next; }
}
function main() { f(); print("done."); }
