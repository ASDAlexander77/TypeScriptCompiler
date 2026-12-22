// A generator is closed where the reading of it ends early (#2355, #2356, #2106). Not under -mm=own, where a generator with no
// type written has no return()
function* endless() {
    try {
        while (true) yield 1;
    } finally {
        console.log("closed");
    }
}
function* typed(): Generator<number> {
    try {
        yield 1;
        yield 2;
    } finally {
        console.log("typed closed");
    }
}

// through an Iterator (an Iterable has no return() until the library declares it, #2355)
function first<T>(it: Iterator<T>): T | undefined {
    for (const x of it) return x;
    return undefined;
}
console.log(first(endless()), first(typed()));

// by a pattern
const [z] = endless();
console.log(z);
const [a, b] = typed();
console.log(a, b);
const [c, d, e] = typed();
console.log(c, d, e);
const [f, ...rest] = typed();
console.log(f, rest);
class Three {
    n = 0;
    next() {
        this.n++;
        return { value: this.n, done: this.n > 3 };
    }
    return() {
        console.log("returned");
        return { value: 0, done: true };
    }
    [Symbol.iterator]() {
        return this;
    }
}
const [m] = new Three();
const [n, o, p, q] = new Three();
console.log(m, n, o, p, q);

// by a generator that loops over it
function* each(it: Iterator<number>) {
    for (const x of it) yield x;
}
for (const x of each(endless())) {
    console.log(x);
    break;
}
function* take<T>(n: number, it: Iterator<T>) {
    let i = 0;
    for (const x of it) {
        yield x;
        if (++i >= n) return;
    }
}
console.log([...take(3, endless())]);
console.log([...take(5, typed())]);

console.log("done.");
