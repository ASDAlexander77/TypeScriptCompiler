// -mm=own rejects: `ft[1]` is returned out of a `try`, and the `finally` reads the field after the return
// has taken it out of the tuple.
function f(n: number) {
    const ft: [number, number[]] = [n, [n, n + 1]];
    try {
        return ft[1];
    } finally {
        print(ft[1].length);
    }
}
function main() { print(f(3)[1]); }
