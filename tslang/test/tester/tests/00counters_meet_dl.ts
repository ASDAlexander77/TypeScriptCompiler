// Two counters that go toward each other over typed arrays (#2524): the copy CountersMeetPass makes reads and
// writes with no window check of either counter. (quick-shapes-ir.cmake reads the IR and runs the program.)
export function reverseDoubles(a: Float64Array): void {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

export function reverseInts(a: Int32Array): void {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

export function sameBothWays(a: Uint8Array): boolean {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) {
        if (a[i] != a[j]) return false;
    }

    return true;
}

function value(i: int): int {
    return ((i * 7) % 23) - 11;
}

function main() {
    const lengths = [0, 1, 2, 3, 4, 5, 8, 9, 64, 65, 1000, 1001];
    for (const n of lengths) {
        const doubles = new Float64Array(n);
        const ints = new Int32Array(n);
        const bytes = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
            doubles[i] = value(i) * 0.5;
            ints[i] = value(i);
            bytes[i] = i < n - 1 - i ? i & 255 : (n - 1 - i) & 255;
        }

        reverseDoubles(doubles);
        reverseInts(ints);
        for (let i = 0; i < n; i++) {
            assert(doubles[i] == value(n - 1 - i) * 0.5, "doubles");
            assert(ints[i] == value(n - 1 - i), "ints");
        }

        assert(sameBothWays(bytes), "the same both ways");
        if (n > 1) {
            bytes[n - 1] = 200;
            assert(!sameBothWays(bytes), "not the same");
        }

        // a part of an array: the window's offset
        if (n >= 8) {
            const part = ints.subarray(2, n - 3);
            reverseInts(part);
            for (let i = 0; i < part.length; i++) assert(part[i] == value(n - 1 - (n - 4 - i)), "part");
            assert(ints[0] == value(n - 1) && ints[1] == value(n - 2) && ints[n - 1] == value(0), "outside the part");
        }
    }

    print("done.");
}
