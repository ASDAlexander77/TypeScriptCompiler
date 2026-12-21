// a generic function given by its name as a callback is made for what it is called with: `[1, 2].map(twice)` was no
// instance ("not all generic types can be identified"), and a recursive one too deep (#2076)
function twice<T>(x: T): T[] { return [x, x]; }
let shown = "";
function show<T>(v: T) { shown += v; }
class Node3<T> { children: Node3<T>[] = []; constructor(public value: T) {} }
function depth<T>(n: Node3<T>): number { return 1 + Math.max(0, ...n.children.map(depth)); }
function main() {
    const r = [1, 2].map(twice);
    assert(r.length == 2 && r[1].join() == "2,2", "map(twice)");
    ["a", "b"].forEach(show);
    assert(shown == "ab", "forEach(show)");
    const root = new Node3(1);
    root.children.push(new Node3(2));
    root.children[0].children.push(new Node3(3));
    assert(depth(root) == 3, "recursive generic callback");
    print("ALL DONE");
}
