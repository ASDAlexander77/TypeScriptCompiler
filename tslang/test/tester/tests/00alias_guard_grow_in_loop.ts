// Loop-splitting guard (GitHub #1144 part b): a loop writing a[i] runs a copy with no growth only when the array
// is already long enough; past its end the original loop grows it as before.

function fill(a: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = i * 2;
    }
}

function fillFrom(a: number[], start: int, n: int) {
    for (let i = start; i < n; i++) {
        a[i] = i * 2;
    }
}

function main() {
    const a: number[] = [1, 2];
    fill(a, 5);
    assert(a.length == 5 && a[1] == 2 && a[4] == 8, "grown past the end");

    const b: number[] = [1, 2, 3];
    fill(b, 3);
    assert(b.length == 3 && b[2] == 4, "exactly long enough");

    const c: number[] = [7];
    fill(c, 0);
    assert(c.length == 1 && c[0] == 7, "no iterations");

    const d: number[] = [1, 1, 1, 1];
    fillFrom(d, 2, 6);
    assert(d.length == 6 && d[1] == 1 && d[2] == 4 && d[5] == 10, "from the middle, past the end");

    const e: number[] = [];
    fill(e, 100);
    assert(e.length == 100 && e[99] == 198, "from empty");

    print("done.");
}
