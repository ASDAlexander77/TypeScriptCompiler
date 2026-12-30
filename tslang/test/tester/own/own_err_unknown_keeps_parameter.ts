// an `unknown` takes the object given to it, as an `any` does: a parameter's is its caller's (#2793)
class Item {
    n = 1;
}

function hold(x: Item) {
    const u: unknown = x;
    return typeof u;
}

print(hold(new Item()));
