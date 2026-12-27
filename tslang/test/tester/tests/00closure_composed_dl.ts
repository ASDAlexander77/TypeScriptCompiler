// `x => f(g(x))` under rc (#2575): `f`, read out of the closure's own box, was held across the call of `g` - counted
// up and down through its type's routines on each call, 120 ms where gc took 34 for 30M calls. The box's copies are
// places no call writes, and who calls the closure holds it while it runs. (quick-shapes-ir.cmake reads the
// closure's code - it has no call that returns nothing - and runs the program.)
type Fn = (x: number) => number;

function compose(f: Fn, g: Fn): Fn {
    return (x: number) => f(g(x));
}

function adder(n: number): Fn {
    return (x: number) => x + n;
}

function scaled(k: number, f: Fn): Fn {
    return (x: number) => k * f(x);
}

function main() {
    const f = compose(adder(1), compose(adder(2), adder(3)));
    let sum: number = 0;
    for (let i = 0; i < 100000; i++) sum += f(i & 7);
    assert(sum == 100000 * 6 + 12500 * 28, "composed");

    const fs: Fn[] = [];
    for (let i = 0; i < 50; i++) fs.push(compose(scaled(2, adder(i)), adder(1)));
    let all: number = 0;
    for (const each of fs) all += each(1);
    assert(all == 2 * (50 * 2 + 1225), "list");
    print([1, 2, 3].map(compose(adder(1), adder(2))).join(","));
    print("done.");
}
