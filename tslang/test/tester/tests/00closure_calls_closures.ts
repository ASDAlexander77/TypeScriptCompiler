// A closure that calls the functions it captures, `(x) => f(g(x))`, is inlined into the loop that runs it (#2594). The
// pass that guesses what a call through a pointer reaches guessed the closure itself for `f` and `g` - a function of
// the same type - and a function that calls itself is inlined nowhere.

function compose(f: (x: number) => number, g: (x: number) => number): (x: number) => number {
    return (x: number) => f(g(x));
}

export function run(n: number): number {
    const h = compose(x => x + 1, x => x * 2);
    let s: number = 0;
    for (let i = 0; i < n; i++) s += h(i);
    return s;
}

// a closure that does reach itself through what it captures still runs
function twice(f: (x: number) => number): (x: number) => number {
    return (x: number) => f(f(x));
}

function main() {
    assert(run(10) == 100);
    assert(run(0) == 0);

    const h = compose(x => x + 1, x => x * 2);
    const hh = compose(h, h);
    assert(hh(3) == 15, "a composed function composed again");
    const hhh = compose(hh, compose(h, x => x - 1));
    assert(hhh(3) == 23, "three deep");

    const four = twice(twice(x => x + 3));
    assert(four(1) == 13);

    print("done.");
}

main();
