interface Item { cat: string; qty: number }
function main() {
    const items: Item[] = [{ cat: "a", qty: 3 }, { cat: "b", qty: 1 }, { cat: "a", qty: 2 }];
    const by = items.reduce<Record<string, number>>((acc, it) => { acc[it.cat] = (acc[it.cat] ?? 0) + it.qty; return acc; }, {});
    print(JSON.stringify(by));
}
