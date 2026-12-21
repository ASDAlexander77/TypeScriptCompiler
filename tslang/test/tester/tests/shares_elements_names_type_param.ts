// `@sharesElements("V")` names the type parameter whose elements a function shares: made for T = number[] and V =
// number, it shares nothing that owns memory, so -mm=own calls it (flatMap of arrays to numbers, #2083)
@sharesElements("V")
function flatMap2<T, V>(xs: T[], func: (v: T) => V[]): V[] {
    const result: V[] = [];
    for (let i = 0; i < xs.length; i++) {
        const mapped = func(xs[i]);
        for (let j = 0; j < mapped.length; j++) result.push(mapped[j]);
    }

    return result;
}

function main() {
    const twice = flatMap2([[1, 2], [3]], x => [x[0] * 2, x.length]);
    assert(twice.length == 4 && twice[0] == 2 && twice[1] == 2 && twice[2] == 6 && twice[3] == 1, "arrays to numbers");
    print("done.");
}
