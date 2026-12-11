// the value of a destructuring assignment is its right side (#1194)
class Point {
    constructor(public x: number, public y: number) {}
}

function main() {
    let a = 0;
    let b = 0;
    const src = { a: 3 };
    const r = ({ a } = src);
    assert(a == 3 && r.a == 3, "object pattern: the value is the source");

    const t = ([b] = [7]);
    assert(b == 7 && t.length == 1, "array pattern: the value is the source");

    let x: number = 0;
    let y: number = 0;
    const p = new Point(1, 2);
    const q = ({ x, y } = p);
    assert(x == 1 && y == 2 && q === p, "a class source: the same instance");

    // chained: each assignment's value feeds the next
    let c = 0;
    let d = 0;
    ({ a: c } = { a: d } = { a: 5 });
    assert(c == 5 && d == 5, "chained patterns");

    // as an argument
    let e = 0;
    const len = ([e] = [9, 8]).length;
    assert(e == 9 && len == 2, "the value used in a member access");

    print("done.");
}
