// -mm=own rejects: `r.items` is returned out of a `try`, and the `finally` reads the field after the return
// has taken it out of the record literal's object.
function f(n: number) {
    const r = { n: n, items: [n] };
    try {
        return r.items;
    } finally {
        print(r.items.length);
    }
}
function main() { print(f(1)[0]); }
