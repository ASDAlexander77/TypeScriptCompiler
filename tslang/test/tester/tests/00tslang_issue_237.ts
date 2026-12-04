// TSLANG 237: under -mm=own emptying a local `int[]` (`grid.length = 0`, `splice`, `pop`) ended borrows of unrelated
// objects, though an element of an `int[]` holds no object. And `xs.length = 0` through `const xs = this.xs` was
// refused as storing the borrow, though `this.xs.length = 0` and `xs.pop()` were not.

class F {
    v = 2.0;
}

class T {
    list: F[] = [new F()];
    xs: int[] = [1, 2];

    get(i: int): F {
        return this.list[i];
    }

    reset(): int {
        const xs = this.xs;
        xs.length = 0;
        xs.push(3);
        return xs[0];
    }
}

function run(t: T, n: int): number {
    const f = t.get(0);
    const grid: int[] = [];
    let s = 0.0;
    for (let k = 0; k < n; k++) {
        s += f.v;
        grid.length = 0;
        grid.push(k);
        grid.splice(0, 0, k);
        grid.pop();
        const churn = new F();
        churn.v = 100.0;
    }

    return s + grid[0];
}

function main() {
    const t = new T();
    const r = run(t, 3);
    print(r);
    assert(r == 8);
    const x = t.reset();
    print(x, t.xs.length);
    assert(x == 3 && t.xs.length == 1);
    print("done.");
}
