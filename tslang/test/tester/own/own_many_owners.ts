class Item
{
    constructor(public n: number) { }
}

function shared(count: int)
{
    const item = new Item(7);
    const all: Item[] = [];
    for (let i = 0; i < count; i++) all.push(item);
    let sum = 0;
    for (const one of all) sum += one.n;
    assert(sum == 7 * count, "every element is the object");
    assert(item.n == 7, "and it is still there");
}

function main()
{
    shared(1000);
    shared(32767);
    shared(32768);
    shared(40000);
    shared(70000);
    print("done.");
}
