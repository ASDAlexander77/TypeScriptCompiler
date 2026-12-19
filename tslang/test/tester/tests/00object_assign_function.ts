// Object.assign into a function: the object a callable interface is - the function to call, then the sources'
// fields (#1937). It was "'Object.assign' into a value of type '(p0: number) => string' is not supported".
interface Formatter {
    (v: number): string;
    prefix: string;
}

function twice(n: number) {
    return n * 2;
}

function main() {
    const f: Formatter = Object.assign((v: number) => "#" + v, { prefix: "p" });
    assert(f(3) == "#3" && f.prefix == "p", "callable interface");

    const g = Object.assign((a: number, b: number) => a + b, { label: "add", arity: 2 });
    assert(g(2, 3) == 5 && g.label == "add" && g.arity == 2, "arrow with fields");

    const t = Object.assign(twice, { kind: "math" }, { level: 1 });
    assert(t(4) == 8 && t.kind == "math" && t.level == 1, "declared function, two sources");

    print("done.");
}
