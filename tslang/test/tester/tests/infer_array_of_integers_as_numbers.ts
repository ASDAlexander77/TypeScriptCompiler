// #2090: T of an array literal of arrays of integers and of a callback's `number[]` is `number[]`, not a union of both

function apply<T, V>(xs: T[], func: (v: T) => V): V[] {
    const r: V[] = [];
    for (const x of xs) {
        r.push(func(x));
    }

    return r;
}

function applyLast<T, V>(func: (v: T) => V, xs: T[]): V[] {
    return apply(xs, func);
}

function main() {
    const lengths = apply([[1, 2], [3]], (x: number[]) => x.length);
    assert(lengths.length == 2 && lengths[0] == 2 && lengths[1] == 1, "lengths");
    const halves = apply([[1, 2], [3]], (x: number[]) => x[0] / 2);
    assert(halves[0] == 0.5 && halves[1] == 1.5, "the elements are numbers");
    const flat = apply([1, 2], (x: number) => x * 2);
    assert(flat[0] == 2 && flat[1] == 4, "numbers");
    const deep = apply([[[1], [2, 3]]], (x: number[][]) => x[1][1] / 2);
    assert(deep[0] == 1.5, "deep");
    const last = applyLast((x: number[]) => x[0] / 2, [[1, 2], [3]]);
    assert(last[0] == 0.5 && last[1] == 1.5, "the callback first");
    print("done.");
}
