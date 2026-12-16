// Not under -mm=own: an `any` read by key, a generator of tuples
interface Generator<T> {
    next: () => { value: T, done: boolean };
}

// an object or an array in an `any` or an `unknown` is still read by key (#1629)
function has(x: unknown) {
    return typeof x === "object" && x !== null && "a" in x;
}

function flat(x: any): string {
    if (Array.isArray(x)) {
        let s = "";
        for (let i = 0; i < x.length; i++) {
            s += flat(x[i]);
        }

        return "[" + s + "]";
    }

    return `${x}`;
}

function* pairs<A>(items: A[]): Generator<[A, string]> {
    for (const item of items) {
        yield [item, "s"];
    }
}

function main() {
    const o: any = { a: { b: { c: 4 } } };
    assert(o.x?.y === undefined && o.x?.y?.z === undefined && o.a?.b?.c == 4);

    let text = "";
    for (const [n, s] of pairs([1, 2])) {
        text += n + s;
    }

    assert(text == "1s2s", text);
    assert(has({ a: 1 }) && !has({ b: 1 }) && !has(5));
    assert(flat([[1], [2, 3]]) == "[[1][23]]");
    print("done.");
}
