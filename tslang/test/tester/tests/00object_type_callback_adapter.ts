// A function whose parameter has an object type, given where a callback over untyped literals (value tuples) is
// expected: the adapter makes each element an object (object-literal references, #1205: "can't assign ...: it takes
// 1 argument(s), 2 expected", the default library's array_find2 and a JSX component's props)
function findIndexOf<T>(items: T[], test: (item: T, index: number) => boolean) {
    for (let i = 0; i < items.length; i++) if (test(items[i], i)) return i;
    return -1;
}

function main() {
    const inventory = [
        { name: "apples", quantity: 2 },
        { name: "cherries", quantity: 5 },
    ];

    function isCherries(fruit: { name: string, quantity: int }) {
        return fruit.name === "cherries";
    }

    assert(findIndexOf(inventory, isCherries) == 1, "index");
    print("done.");
}
