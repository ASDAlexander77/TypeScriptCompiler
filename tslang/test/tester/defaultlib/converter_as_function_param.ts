// String, Number, Boolean given where a parameter is a function (#2017): each is the call that converts, as
// `xs.map(String)` is. It was "failed to legalize operation 'ts.ClassRef'".
interface Fmt {
    (n: number): string;
}

function useFmt(f: Fmt, n: number) {
    return f(n);
}

function useFn(f: (n: number) => string, n: number) {
    return f(n);
}

class Checker {
    run(f: (x: number) => boolean, v: number) {
        return f(v);
    }
}

function parse(f: (s: string) => number, s: string) {
    return f(s);
}

function main() {
    assert(useFmt(String, 4) == "4", "a call-signature interface");
    assert(useFn(String, 5) == "5", "a function type");
    assert(new Checker().run(Boolean, 0) === false, "a method's parameter");
    assert(parse(Number, "7") == 7, "Number");
    assert([1, 0].map(Boolean).join(",") == "true,false", "map, as before");
    print("done.");
}
