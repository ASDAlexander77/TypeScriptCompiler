// #2852: a class that cannot hold what it is given, read in a loop with a callback: the reason is said, not only
// what follows from it
type Item = { name: string; qty: number };
@sharedElements
class Bag<V> {
    items: V[] = [];
    *[Symbol.iterator]() { for (const v of this.items) yield v; }
}
function group(items: Item[]): Bag<Item[]> { const m = new Bag<Item[]>(); return m; }
function main() {
    const g = group([{ name: "pen", qty: 3 }]);
    for (const v of g) print(v.reduce((s, i) => s + i.qty, 0));
}
