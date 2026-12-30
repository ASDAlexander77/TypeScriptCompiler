// A function of numbers given where the caller has an f64 or an f32, the elements of a Float64Array and a Float32Array: it was
// refused, "can't assign '(p0: number) => number' to '(p0: f64, ...) => f64'" (#2717)
class Floats<T> {
    constructor(private items: T[]) { }
    map(f: (v: T, i: number, a: Floats<T>) => T): string {
        let s = "";
        for (let i = 0; i < this.items.length; i++) s += `${f(this.items[i], i, this)};`;
        return s;
    }

    count(f: (v: T, i: number, a: Floats<T>) => boolean): number {
        let n = 0;
        for (let i = 0; i < this.items.length; i++) if (f(this.items[i], i, this)) n++;
        return n;
    }

    reduce(f: (sum: number, v: T) => number): number {
        let s: number = 0;
        for (const v of this.items) s = f(s, v);
        return s;
    }

    compare(f: (a: T, b: T) => number): number { return f(this.items[0], this.items[1]); }
}

function sq(x: number): number { return x * x; }
function add(x: number, y: number): number { return x + y; }
function big(x: number): boolean { return x > 1.6; }
function first(x: number, i: number): number { return i == 0 ? x : -1; }
function scaled(x: number, by = 2): number { return x * by; }
function maybe(x?: number): number { return x ?? 7; }
function one(x: number): int { return 1; }

function run(d: number) {
    const doubles = new Floats<f64>([<f64>1.5, <f64>2]);
    assert(doubles.map(sq) == "2.25;4;", "f64 map");
    assert(doubles.map(first) == "1.5;-1;", "f64 with the index");
    assert(doubles.map(scaled) == "0;2;", "f64 with a default");
    assert(doubles.map(maybe) == "1.5;2;", "f64 for an optional");
    assert(doubles.map(one) == "1;1;", "an integer result");
    assert(doubles.count(big) == 1, "f64 filter");
    assert(doubles.reduce(add) == 3.5, "f64 reduce");
    assert(doubles.compare((x: number, y: number) => y - x) == 0.5, "f64 compare");
    assert(doubles.map((x: number) => x + d) == "2.5;3;", "f64, a closure");

    const singles = new Floats<f32>([<f32>1.5, <f32>2]);
    assert(singles.map(sq) == "2.25;4;", "f32 map");
    assert(singles.count(big) == 1, "f32 filter");
    assert(singles.reduce(add) == 3.5, "f32 reduce");
    assert(singles.map((x: number) => x + d) == "2.5;3;", "f32, a closure");
}

function half(x: f64): f64 { return x / 2; }
function apply(f: (x: number) => number): number { return f(3); }

function main() {
    run(1);
    assert(apply(half) == 1.5, "a function of f64 given as one of numbers");
    print("done.");
}
