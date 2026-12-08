// A loop whose first index is below zero still stops the program at its first store when loops are split
// (GitHub #1144 part b): `i < n`, the array long enough for every other index.
@noinline function fillFromTo(a: number[], start: int, n: int) {
    for (let i = start; i < n; i++) {
        a[i] = 1;
    }
}

function main() {
    const a: number[] = [];
    for (let i = 0; i < 100; i++) a.push(i);
    print("printed before", a.length);
    fillFromTo(a, -1, 50);
    print("not reached");
}
