// Loop-splitting guard (GitHub #1144 part b): a loop writing a[i] whose body also changes the array's length -
// directly or in a call - must keep checking the length on every iteration: none of these may run in a copy of
// the loop that assumed the array long enough. Through another name for the array: 00alias_guard_shrink_alias.ts.

function popEach(a: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = i;
        a.pop();
    }
}

function clearAt(a: number[], n: int, at: int) {
    for (let i = 0; i < n; i++) {
        a[i] = 9;
        if (i == at) {
            a.length = 0;
        }
    }
}

function shrinkTo(x: number[], size: int) {
    x.length = size;
}

function shrinkInCall(a: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = i + 1;
        shrinkTo(a, i);
    }
}

function pushEach(a: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = i;
        a.push(100);
    }
}

function main() {
    // each write lands, then the last element goes: from i == 3 on each write grows the array over slots pop
    // zeroed, and its pop takes that write back: [0, 1, 2, 0, 0]
    const a: number[] = [0, 0, 0, 0, 0, 0];
    popEach(a, 6);
    assert(a.length == 5 && a[1] == 1 && a[2] == 2 && a[3] == 0 && a[4] == 0, "pop in the loop");

    // emptied at i == 1: the later writes grow it again over zeroed slots
    const b: number[] = [1, 2, 3, 4];
    clearAt(b, 4, 1);
    assert(b.length == 4 && b[0] == 0 && b[1] == 0 && b[2] == 9 && b[3] == 9, "length = 0 in the loop");

    // each turn writes a[i] and then cuts the array to i elements, dropping that write: zeros are left
    const d: number[] = [5, 5, 5, 5];
    shrinkInCall(d, 4);
    assert(d.length == 3 && d[0] == 0 && d[1] == 0 && d[2] == 0, "shrunk in a call");

    const e: number[] = [];
    pushEach(e, 3);
    assert(e.length == 4 && e[0] == 0 && e[1] == 1 && e[2] == 2 && e[3] == 100, "push in the loop");

    print("done.");
}
