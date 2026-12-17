// `...(c ? { a } : {})` and `...(c && { a })` in an object literal (#1714)
// (-mm=own refuses a field taken out of the object the condition chose, where it has an owner)

interface Todo {
    id: number;
    tags?: string[];
}

const make = (tags?: string[]): Todo => ({ id: 1, ...(tags ? { tags } : {}) });
const also = (tags?: string[]): Todo => ({ id: 2, ...(tags && { tags }) });
const list = (tags?: string[]): Todo[] => [{ id: 3, ...(tags ? { tags: tags } : {}) }];

assert(make().tags === undefined && make(["a"]).tags!.length == 1, "a field or none");
assert(also().tags === undefined && also(["a", "b"]).tags!.length == 2, "&&");
assert(list().length == 1 && list(["a"])[0].tags![0] == "a", "in an array of a declared type");

const over = (b: boolean) => ({ a: 5, ...(b ? { a: 1 } : {}), z: 3 });
assert(over(true).a == 1 && over(false).a == 5 && over(false).z == 3, "an earlier field stays");

const both = (b: boolean) => ({ ...(b ? { a: 1, b: "x" } : { a: 2 }) });
assert(both(true).a == 1 && both(true).b == "x" && both(false).a == 2 && both(false).b === undefined, "a field of both");

class Item {
    constructor(public name: string) {
    }
}

for (let i = 0; i < 100; i++) {
    const item = i % 2 ? new Item("n" + i) : undefined;
    const o = { i, ...(item ? { item, names: ["a" + i] } : {}) };
    assert(o.i == i, "i");
    assert(i % 2 ? o.item!.name == "n" + i && o.names!.length == 1 : o.item === undefined && o.names === undefined, "an object");
}

print("done.");
