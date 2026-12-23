// The count word is 32 bits: under own 32,767 owners beyond the first, or WeakRefs, are what it holds.
// Past that the object is never freed, and stays usable.
class Item
{
    constructor(public n: number) { }
}

function weak(count: int)
{
    const item = new Item(7);
    const refs: WeakRef<Item>[] = [];
    for (let i = 0; i < count; i++) refs.push(new WeakRef<Item>(item));
    let sum = 0;
    for (const ref of refs) { const target = ref.deref(); if (target) sum += target.n; }
    assert(sum == 7 * count, "every WeakRef gives the object");
}

function main()
{
    weak(1000);
    weak(32766);
    weak(32767);
    weak(32768);
    weak(40000);
    weak(70000);
    print("done.");
}
