// `.length` (an index) and an f32 given to a type parameter that extends number (#1669)
function first<T, K extends number>(xs: T[], f: (x: T) => K): K {
    return f(xs[0]);
}

function longest<T, K extends number | string>(xs: T[], f: (x: T) => K): T {
    let best = xs[0];
    for (const x of xs) if (f(x) > f(best)) best = x;
    return best;
}

function same<K extends number>(x: K): K {
    return x;
}

function main() {
    const words = ["aa", "b", "cccc"];
    assert(first(words, s => s.length) == 2 && first([3, 1], n => -n) == -3);
    assert(longest(words, s => s.length) == "cccc" && longest(words, s => s) == "cccc" && longest([3, 1, 2], n => -n) == 1);
    const half: f32 = 0.5;
    assert(same(words.length) == 3 && same(half) == 0.5 && same(words.length) / 2 == 1.5);
    print("done.");
}

main();
