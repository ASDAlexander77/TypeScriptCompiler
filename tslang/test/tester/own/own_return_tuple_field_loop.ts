// -mm=own: a field of a local tuple declared from a literal is returned, the tuple ending there: the
// field moves out of it, and the tuple's release frees the rest; looped.
function fresh(n: number) {
    const ft: [number, number[]] = [n, [n, n + 1]];
    return ft[1];
}

function freshLet(n: number) {
    let t: [string, number[]] = ["a", [n]];
    t[0] = "b";
    return t[1];
}

function main() {
    let s: number = 0;
    for (let i = 0; i < 10000; i++) {
        const a = fresh(i);
        a[0] = 9;
        a.push(i);
        s += a[0] + a[1] + a[2] + a.length;
        s += freshLet(i)[0];
    }
    print(s);
    print("done.");
}
