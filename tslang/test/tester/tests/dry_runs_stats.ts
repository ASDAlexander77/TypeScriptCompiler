// MLIR generation counters (TSLANG_MLIRGEN_STATS=1, test-mlirgen-stats): what a function whose return type is
// declared costs before its real generation - a return-type dry run, its body in the discovery pass - and what
// the loop scans and locations cost. The program's output stays the same whatever the counts.

function f1(a: number): number {
    return a + 1;
}

function f2(a: number): number {
    let s = 0;
    for (let i = 0; i < a; i++) {
        s += i;
    }
    return s;
}

function f3(s: string): string {
    return s + "!";
}

function f4(a: number, b: number): boolean {
    return a < b;
}

function f5(): void {
    print("f5");
}

class Box {
    v: number = 2;
    twice(): number {
        return this.v * 2;
    }
    plus(n: number): number {
        return this.v + n;
    }
}

// no declared return type: its body is the only way to learn it
function inferred(a: number) {
    return a * 3;
}

// an arrow inside reads the function's parameter: the arrow's captures are found by its own dry run
function withArrow(k: number): number {
    const add = (x: number) => x + k;
    return add(1);
}

// an arrow whose return type is declared: what it captures (a parameter, a local, not its own `x`) is found by a scan
// of its names, with no dry run (cheap dry runs phase 3)
function withDeclaredArrow(k: number): number {
    const offset = k + 1;
    const x = 100;
    const scale = (x: number): number[] => [x * k, x + offset];
    const pair = scale(2);
    return pair[0] + pair[1];
}

// no declared return type and no `return <value>`: void, which needs no dry run to know (cheap dry runs phase 2 A) -
// a function, a constructor, a method, a setter, and a method with a bare `return;`
function logTwice(s: string) {
    print(s);
    print(s);
}

class Counter {
    n: number = 0;
    constructor(start: number) {
        this.n = start;
    }
    bump() {
        this.n++;
    }
    set value(v: number) {
        this.n = v;
    }
    reset(to: number) {
        if (to < 0) {
            return;
        }
        this.n = to;
    }
}

// (compiled with --no-default-lib, so the counts are this file's alone: no `Generator<T>` to declare it with)
function* gen() {
    yield 1;
    yield 2;
}

function main() {
    // nested in a function: keeps its dry run, and so does the arrow in it, which reads its parameter
    function nested(n: number): number {
        const plus = (x: number) => x + n;
        return plus(2);
    }
    print("captured", nested(3));
    print(f1(1), f2(4), f3("a"), f4(1, 2));
    f5();
    const b = new Box();
    print(b.twice(), b.plus(1));
    print(inferred(2), withArrow(4));
    print("scanned", withDeclaredArrow(3));
    logTwice("twice");
    const counter = new Counter(5);
    counter.bump();
    counter.reset(-1);
    print(counter.n);
    counter.value = 1;
    counter.reset(7);
    print(counter.n);
    let total: number = 0;
    for (const v of gen()) {
        total += v;
    }
    print(total);
    // a loop in a loop: the inner loop's parts are scanned for its own head and again for the outer loop's
    let rows: number = 0;
    let r: number = 0;
    while (r < 3) {
        for (let c = 0; c < 2; c++) {
            rows += c;
        }
        r++;
    }
    print(rows);
    print("done.");
}
