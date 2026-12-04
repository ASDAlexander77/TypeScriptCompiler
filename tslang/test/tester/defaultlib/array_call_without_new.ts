// `Array(n)` without `new` is `new Array(n)`, as in JavaScript: an array of n elements that can be written to (it was
// the default library's static class Array: "can't resolve property '.index' of class 'Array'"). Against the real
// default library: without it there is no Array to call.
function main() {
    const n = 3;
    const a = Array(n);
    a[0] = 1;
    a[2] = 7;
    print(a.length, a[0], a[2]);
    assert(a.length == 3);
    assert(a[0] == 1 && a[2] == 7);

    const b = Array<number>(2);
    b[1] = 5;
    assert(b.length == 2 && b[1] == 5);

    const c: string[] = Array(2);
    c[0] = "x";
    assert(c.length == 2 && c[0] == "x");

    // the elements of the type it is given to, not of the length's
    const e: boolean[] = new Array(2);
    e[1] = true;
    assert(e.length == 2 && e[1]);

    const d = Array(1, 2, 3);
    assert(d.length == 3 && d[2] == 3);

    a.push(9);
    assert(a.length == 4 && a[3] == 9);

    print("done.");
}
