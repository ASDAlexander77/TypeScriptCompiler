// TSLANG 233: a constructor that keeps its rest array, its class given as a value, with '@copies' (spec 71): it
// keeps a copy (under -mm=own; the other models keep the array itself)
class L {
    items: number[];
    @copies
    constructor(...items: number[]) {
        this.items = items;
    }
}

function make(c: new (...args: number[]) => L): L {
    return new c(1, 2, 3);
}

function main() {
    const l = make(L);
    assert(l.items.length == 3 && l.items[2] == 3);
    let total = 0;
    for (let i = 0; i < 1000; i++) {
        total += make(L).items.length;
    }

    assert(total == 3000);
    print("done.");
}
