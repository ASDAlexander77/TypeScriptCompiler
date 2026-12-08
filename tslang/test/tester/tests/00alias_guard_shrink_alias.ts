// Loop-splitting guard (GitHub #1144 part b): a loop writing a[i] while the same array is emptied through another
// name must keep checking the length on every iteration. Not own: -mm=own refuses a second name for a parameter
// the function keeps (it asks for @copies, which would copy the array).

function clearThroughAlias(a: number[], n: int, at: int) {
    const b = a;
    for (let i = 0; i < n; i++) {
        a[i] = 9;
        if (i == at) {
            b.length = 0;
        }
    }
}

function main() {
    // emptied at i == 1: the later writes grow it again over zeroed slots
    const c: number[] = [1, 2, 3, 4];
    clearThroughAlias(c, 4, 1);
    assert(c.length == 4 && c[0] == 0 && c[1] == 0 && c[2] == 9 && c[3] == 9, "length = 0 through another name");

    print("done.");
}
