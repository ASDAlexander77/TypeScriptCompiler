class Item { constructor(public v: number) {} }
class Taker { constructor(items: Item[]) { items.pop(); } }

function main() {
    const items = [new Item(7)];
    const first = items[0];
    new Taker(items);
    print(first.v);
}
