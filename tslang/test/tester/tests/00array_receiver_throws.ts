// A push whose argument replaces the array and then throws: the array read before is given back, and nothing is pushed.
class Bag {
    items: number[] = [];
    names: string[] = [];

    next(x: number, bad: boolean): number {
        this.items = [x, x, x];
        if (bad) throw 1;
        return x;
    }

    name(x: number): string {
        this.names = [`first${x}`];
        if (x % 3 == 0) throw "no name";
        return `name${x}`;
    }
}

let shared: string[] = [];

function sharedName(x: number): string {
    shared = [`shared${x}`];
    if (x % 3 == 0) throw 2;
    return `more${x}`;
}

function one(bag: Bag, x: number) {
    bag.items.push(bag.next(x, true));
}

function main() {
    const bag = new Bag();
    let caught = 0;
    let finals = 0;
    for (let i = 0; i < 300; i++) {
        try { bag.items.push(bag.next(i, i % 2 == 0)); } catch (e) { caught++; }
        assert(bag.items.length == 3 && bag.items[0] == i, "a field");
        try { bag.names.unshift(bag.name(i)); } catch (e) { caught++; }
        assert(bag.names.length == 1 && bag.names[0] == `first${i}`, "a field of texts");
        try { shared.push(sharedName(i)); } catch (e) { caught++; }
        assert(shared.length == 1 && shared[0] == `shared${i}`, "a variable");
        try { one(bag, i); } catch (e) { caught++; }
        assert(bag.items.length == 3 && bag.items[2] == i, "out of the function");
        try {
            try { bag.names.push(bag.name(i)); } finally { finals++; }
        } catch (e) { caught++; }
    }

    assert(caught == 150 + 100 + 100 + 300 + 100, "caught");
    assert(finals == 300, "finally");
    print("done.");
}
