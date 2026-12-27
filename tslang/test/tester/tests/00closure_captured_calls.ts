// A closure that calls two functions it captured (`x => f(g(x))`, #2575): the copies its box holds are places no call
// writes, and who calls the closure holds it while it runs - so under rc the second one is not counted up and down
// around the first one's call. Here the closures called let go of what holds the running closure, in each kind of
// place a closure is kept in, and what they captured is used after that (#2578: who calls a closure holds it while it
// runs). (quick-shapes-ir.cmake reads `composed` under rc; the test runner runs the program.)
type Fn = (x: number) => number;

function compose(f: Fn, g: Fn): Fn {
    return (x: number) => f(g(x));
}

function adder(n: number): Fn {
    return (x: number) => x + n;
}

function label(text: string, f: Fn, g: Fn): (x: number) => string {
    return (x: number) => text + ":" + f(g(x)) + ":" + text.length;
}

let held: Fn = adder(0);

class Keeper {
    run: Fn = adder(0);
    name: (x: number) => string = (x: number) => "";
}

const keeper = new Keeper();
const list: Fn[] = [];

function dropGlobal(): Fn {
    return (x: number) => {
        held = adder(100);
        return x + 1;
    };
}

function dropField(k: Keeper): Fn {
    return (x: number) => {
        k.run = adder(200);
        k.name = (y: number) => "gone";
        return x + 2;
    };
}

function dropElement(a: Fn[]): Fn {
    return (x: number) => {
        a[0] = adder(300);
        a.length = 0;
        return x + 3;
    };
}

function chain(depth: int): Fn {
    let f = adder(1);
    for (let i = 0; i < depth; i++) {
        f = compose(f, adder(i));
    }

    return f;
}

export function composed(n: int): number {
    const f = compose(adder(1), compose(adder(2), adder(3)));
    let sum: number = 0;
    for (let i = 0; i < n; i++) sum += f(i & 7);
    return sum;
}

function main() {
    // a local's
    assert(composed(1000) == 1000 * 6 + 125 * 28, "local");

    // a global's, given a new value by the closure it calls first
    held = compose(adder(10), dropGlobal());
    assert(held(1) == 12, "global");
    assert(held(1) == 101, "global after");

    // a field's
    keeper.run = compose(adder(20), dropField(keeper));
    assert(keeper.run(1) == 23, "field");
    assert(keeper.run(1) == 201, "field after");

    // (with a string captured beside them)
    keeper.name = label("text" + keeper.run(0), adder(30), dropField(keeper));
    assert(keeper.name(1) == "text200:33:7", "field with a string");
    assert(keeper.name(1) == "gone", "field with a string after");

    // an array element's
    list.push(compose(adder(40), dropElement(list)));
    assert(list[0](1) == 44, "element");
    assert(list.length == 0, "element after");

    // many deep, made and dropped again and again
    let total: number = 0;
    for (let round = 0; round < 200; round++) {
        const deep = chain(round % 9);
        total += deep(round);
    }

    assert(total > 0, "chains");

    print("done.");
}
