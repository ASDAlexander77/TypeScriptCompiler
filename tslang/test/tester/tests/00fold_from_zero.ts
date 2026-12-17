// a type parameter known from the literal 0 alone, and a callback whose result says it is a number (#1672)
function fold<T, V>(xs: T[], f: (sum: V, x: T) => V, first: V): V {
    let result = first;
    for (const x of xs) result = f(result, x);
    return result;
}

function add(a: number, b: number): number {
    return a + b;
}

function main() {
    const xs: number[] = [1.5, 2.25];
    const half = 0.5;
    assert(fold(xs, (a, b) => a + b, 0) == 3.75 && fold(xs, add, 0) == 3.75 && fold(xs, (a, b) => a + b, 1) == 4.75);
    assert(fold(xs, (a, b) => { if (b > 2) return a + b * half; return a; }, 0) == 1.125);
    assert(fold([{ p: 1.5, q: 2 }, { p: 2.25, q: 1 }], (s, i) => s + i.p * i.q, 0) == 5.25);
    // integers stay integers, and text text
    const count = fold(xs, (n, x) => n + 1, 0);
    assert(count == 2 && xs[count - 1] == 2.25 && fold([1, 2], (a, b) => a + b, 0) == 3);
    assert(fold(["a", "bb"], (n, s) => n + s.length, 0) == 3 && fold([1, 2], (s, x) => s + x, "") == "12");
    print("done.");
}

main();
