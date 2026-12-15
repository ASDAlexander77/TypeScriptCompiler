// A local with no type written whose initializer is a function reading the local (a recursive arrow, a
// recursive function expression) takes its type from the function's written signature (#1468): it was
// "can't resolve name: f" inside a function, though it worked at the top level of a module.

function sum(n: number): number {
    const f = (k: number): number => k <= 0 ? 0 : k + f(k - 1);
    return f(n);
}

function fact(n: number): number {
    const g = function (k: number): number { return k <= 1 ? 1 : k * g(k - 1); };
    return g(n);
}

function stars(n: number): string {
    let s = (k: number): string => k > 0 ? s(k - 1) + "*" : "";
    return s(n);
}

function fib(n: number): number {
    // optional and default parameters keep their form in the type
    const fb = (k: number, a: number = 0, b?: number): number => k == 0 ? a : fb(k - 1, b ?? 1, a + (b ?? 1));
    return fb(n);
}

function main() {
    assert(sum(4) == 10, "sum");
    assert(fact(5) == 120, "fact");
    assert(stars(3) == "***", "stars");
    assert(fib(10) == 55, "fib");

    // in a loop: each iteration's arrow reads its own variable
    let total = 0;
    for (let i = 0; i < 5; i++) {
        const down = (k: number): number => k <= 0 ? i : down(k - 1);
        total += down(3);
    }
    assert(total == 10, "loop");

    print("done.");
}
