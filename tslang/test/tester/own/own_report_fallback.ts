// --own-report with --own-fallback=count: the counted object is warned about and reported
class Node { constructor(public v: number) {} }
class Holder { node: Node | null = null; }

function main() {
    const n = new Node(1);
    const h = new Holder();
    const g = new Holder();
    h.node = n;
    g.node = n;
    print(h.node!.v, g.node!.v);
}
