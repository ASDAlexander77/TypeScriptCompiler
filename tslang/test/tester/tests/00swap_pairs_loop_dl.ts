// Two elements of an array swapped by a destructuring, in steps of two up to the array's length (#2574): the loop
// has no growing store, so no pass gave its s32 counter the word that it does not wrap against the 64-bit length;
// it had no count and stayed scalar. CounterStepRoomPass gives the step its room under the length, and the wide
// index of `a[i + 1]` is the counter and one. (quick-shapes-ir.cmake reads the IR and runs the program.)
export function swapPairs(a: number[]): void {
    for (let i = 0; i + 1 < a.length; i += 2) [a[i], a[i + 1]] = [a[i + 1], a[i]];
}

export function swapPairsBy(a: number[], n: int): void {
    for (let i = 0; i + 1 < n; i += 2) [a[i], a[i + 1]] = [a[i + 1], a[i]];
}

// (three apart, the second two ahead)
export function swapThirds(a: number[]): void {
    for (let i = 0; i + 2 < a.length; i += 3) [a[i], a[i + 2]] = [a[i + 2], a[i]];
}

function value(i: int): number {
    return ((i * 7) % 23) - 11 + 0.5;
}

function main() {
    const lengths = [0, 1, 2, 3, 4, 7, 8, 9, 64, 65, 1000, 1001];
    for (const length of lengths) {
        const a: number[] = [];
        const b: number[] = [];
        const c: number[] = [];
        for (let i = 0; i < length; i++) {
            a.push(value(i));
            b.push(value(i));
            c.push(value(i));
        }

        swapPairs(a);
        const n = length - 3;
        swapPairsBy(b, n);
        swapThirds(c);
        for (let i = 0; i < length; i++) {
            const first = i - (i % 2);
            assert(a[i] == (first + 1 < length ? value(i == first ? i + 1 : i - 1) : value(i)), "pairs");
            assert(b[i] == (first + 1 < n ? value(i == first ? i + 1 : i - 1) : value(i)), "pairs to a count");
            const third = i - (i % 3);
            const moved = third + 2 < length && i != third + 1;
            assert(c[i] == (moved ? value(i == third ? i + 2 : i - 2) : value(i)), "thirds");
        }

        assert(a.length == length && b.length == length && c.length == length, "lengths");
    }

    print("done.");
}
