// own-array-write-inside.cmake: under -mm=own a write inside the array is a store and nothing else
export function w(a: number[], i: int) {
    a[i] = 1;
}

function main() {
    const a: number[] = [0, 0];
    w(a, 1);
    assert(a[1] == 1, "written");
    print("done.");
}
