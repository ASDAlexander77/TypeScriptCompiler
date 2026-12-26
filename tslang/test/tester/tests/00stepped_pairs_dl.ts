// Elements of typed arrays taken two at a time (#2525): the step of two gets its room under the bound
// (CounterStepRoomPass), so the loop has a count and loses its window checks. (quick-shapes-ir.cmake reads the IR
// and runs the program.)
export function sumsAndDifferences(a: Float64Array, o: Float64Array, n: int): void {
    for (let i = 0; i + 1 < n; i += 2) {
        o[i] = a[i] + a[i + 1];
        o[i + 1] = a[i] - a[i + 1];
    }
}

export function swapEach(a: Int32Array, n: int): void {
    for (let i = 0; i + 1 < n; i += 2) {
        const t = a[i];
        a[i] = a[i + 1];
        a[i + 1] = t;
    }
}

function value(i: int): int {
    return ((i * 7) % 23) - 11;
}

function main() {
    const lengths = [0, 1, 2, 3, 8, 9, 64, 65, 1000, 1001];
    for (const length of lengths) {
        // (to the end, short of it, past it - where nothing is read or written - and below 0)
        const counts = [length, length - 3, length + 5, -4];
        for (const n of counts) {
            const a = new Float64Array(length);
            const o = new Float64Array(length);
            const ints = new Int32Array(length);
            for (let i = 0; i < length; i++) {
                a[i] = value(i) * 0.5;
                o[i] = 100;
                ints[i] = value(i);
            }

            sumsAndDifferences(a, o, n);
            swapEach(ints, n);
            for (let i = 0; i < length; i++) {
                // the pair i is in was taken when its second element is below n
                const first = i - (i % 2);
                const inside = first + 1 < length;
                if (first + 1 < n) {
                    const x = value(first) * 0.5;
                    const y: number = inside ? value(first + 1) * 0.5 : 0;
                    assert(o[i] == (i == first ? x + y : x - y), "pair");
                    if (inside) assert(ints[i] == value(i == first ? i + 1 : i - 1), "swapped");
                } else {
                    assert(o[i] == 100, "left");
                    assert(ints[i] == value(i), "not swapped");
                }
            }
        }
    }

    print("done.");
}
