// `xs.map(f)` of `f: Conv<A, B>`, a generic interface of one call signature: the function type (#2016). It crashed.
interface Conv<A, B> {
    (a: A): B;
}

function apply<A, B>(xs: A[], f: Conv<A, B>): B[] {
    return xs.map(f);
}

function main() {
    assert(apply([1, 2], x => "n" + x).join(",") == "n1,n2", "parameter type from the interface");
    assert(apply([1, 2], (x: number) => "t" + x).join(",") == "t1,t2", "typed parameter");
    assert(apply<number, string>([1, 2], x => "e" + x).join(",") == "e1,e2", "type arguments given");
    print("done.");
}
