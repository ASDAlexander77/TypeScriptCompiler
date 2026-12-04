// The line table a debugger steps through (debug-info-steps.cmake checks the rows of each function):
// one stop at each statement, the way out at the closing brace, nothing in the compiler's own glue.
class Point {
    constructor(public x: number, public y: number) {}

    len() {
        return this.x * this.x +
            this.y * this.y;
    }
}

function sum(arr: number[]) {
    let total = 0;
    for (const v of arr) {
        total += v;
    }

    return total;
}

function make() {
    return 5;
}

function noop() {}

// the initializers run first, the one written after the constructor too
class Fields {
    v = make();
    constructor() {
        print("ctor");
    }
    w = make();
}

function main() {
    const p = new Point(3, 4);
    const s = "len=" + p.len();
    print(s);
    const a = [1, 2, 3];
    const t = sum(a);
    print(t);
    if (t > 5) {
        print("big");
    }

    a.forEach((x) => {
        print(x);
    });
    noop();
    const f = new Fields();
    print(f.v + f.w);
}
