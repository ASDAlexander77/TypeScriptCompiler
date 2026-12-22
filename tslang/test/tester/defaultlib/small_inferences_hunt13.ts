// typeof over null and undefined (#2126), a const arrow passed to a call in its own body (#2128), an array of another's
// length (#2129), a class's type argument from an arrow's body (#2133)
class Lazy<T> {
    f: () => T;
    constructor(f: () => T) { this.f = f; }
}

const seen: string[] = [];
const visit = (n: number) => { if (n > 2) return; seen.push("" + n); [n + 1].forEach(visit); };

function kind(v: string | number | null | undefined) {
    switch (typeof v) {
        case "string": return "s" + v.length;
        case "number": return "n" + (v + 1);
        default: return v === null ? "null" : "undefined";
    }
}

function lengthOf(v: string | number | null | undefined) { return typeof v === "string" ? v.length : -1; }

function main() {
    assert(kind("abc") == "s3" && kind(1) == "n2", "the cases of a switch");
    assert(kind(null) == "null" && kind(undefined) == "undefined", "the default");
    assert(lengthOf("ab") == 2 && lengthOf(null) == -1 && lengthOf(undefined) == -1 && lengthOf(3) == -1, "an if");

    visit(0);
    assert(seen.join() == "0,1,2", "an arrow that passes itself on");

    const from = [1, 2, 3];
    const a: number[] = new Array(from.length);
    a[0] = 5;
    assert(a.length == 3 && a[0] == 5, "an array of another's length");

    let calls = 0;
    const l = new Lazy(() => { calls++; return "v"; });
    assert(l.f() == "v" && calls == 1, "a type argument from a body");
    print("done.");
}
