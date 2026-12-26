// A binary search over a typed array: the middle of two values that close in on each other stays between where
// they started, so the test of it against the array's window goes, in a copy of the loop run when the two start
// inside (#2556). Anything else runs the loop as it was.
export function search(a: Int32Array, key: int): int {
    let lo = 0, hi = a.length;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// between two given places, which may be outside the array
export function searchBetween(a: Int32Array, key: int, from: int, to: int): int {
    let lo = from, hi = to;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// leaves as soon as it has the key
function find(a: Float64Array, key: number): int {
    let lo = 0, hi = a.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        const v = a[mid];
        if (v == key) return mid;
        if (v < key) lo = mid + 1; else hi = mid;
    }
    return -1;
}

// the same search with the window test written out
function reference(a: Int32Array, key: int, from: int, to: int): int {
    let lo = from, hi = to;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        let v = 0;
        if (mid >= 0 && mid < a.length) v = a[mid];
        if (v < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

function main() {
    const a = new Int32Array(1000);
    for (let i = 0; i < 1000; i++) a[i] = i * 3;
    for (let k = -4; k < 3010; k += 5) {
        let want = 0;
        while (want < 1000 && a[want] < k) want++;
        assert(search(a, k) == want, "search");
        assert(searchBetween(a, k, 0, 1000) == want, "between the ends");
    }
    assert(search(new Int32Array(0), 5) == 0, "none");
    assert(search(new Int32Array(1), 5) == 1 && search(new Int32Array(1), -5) == 0, "one");

    // a part of it, an empty part, the ends the wrong way round
    assert(searchBetween(a, 300, 50, 200) == 100 && searchBetween(a, 0, 50, 200) == 50 && searchBetween(a, 9000, 50, 200) == 200, "a part");
    assert(searchBetween(a, 300, 70, 70) == 70 && searchBetween(a, 300, 90, 20) == 90, "no part");
    // past the end and from below 0, where the copy is not the one run: an element that is not there reads as
    // 0 in an int, as before
    assert(searchBetween(a, 5000, 0, 2000) == reference(a, 5000, 0, 2000), "past the end");
    assert(searchBetween(a, 30, -500, 1000) == reference(a, 30, -500, 1000), "from below 0");
    assert(searchBetween(a, -7, -500, 1500) == reference(a, -7, -500, 1500), "both");
    // a window of the array
    const part = a.subarray(100, 300);
    assert(search(part, 600) == 100 && search(part, 0) == 0 && search(part, 9000) == 200, "a window");

    const f = new Float64Array(777);
    for (let i = 0; i < 777; i++) f[i] = i * 0.5;
    assert(find(f, 0) == 0 && find(f, 388) == 776 && find(f, 100.5) == 201 && find(f, 100.25) == -1 && find(f, -1) == -1, "find");

    print("done.");
}
