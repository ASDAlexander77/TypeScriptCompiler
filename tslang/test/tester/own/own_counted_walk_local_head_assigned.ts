// -mm=own: a walk from a local head, the head given another value while the walk still reads the list: counted, with a
// warning (USER RULING 11-27), printing what gc does. Was own_err_walk_local_head_assigned: refused (#1292).
class Node { constructor(public value: number, public next: Node | undefined) {} }
function f() {
    let head: Node | undefined = new Node(1, new Node(2, undefined)); let node = head;
    while (node) { head = undefined; print(node.value); node = node.next; }
}
function main() { f(); print("done."); }
