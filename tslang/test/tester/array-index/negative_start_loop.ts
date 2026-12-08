// A loop whose first index is below zero still stops the program at its first store when loops are split
// (GitHub #1144 part b): `i < a.length`, the array long enough for every other index.
@noinline function fillFrom(a: number[], start: int) {
    for (let i = start; i < a.length; i++) {
        a[i] = 1;
    }
}

function main() {
    const a: number[] = [];
    for (let i = 0; i < 100; i++) a.push(i);
    print("printed before", a.length);
    fillFrom(a, -1);
    print("not reached");
}
