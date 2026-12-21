// A generic interface of one call signature (`interface Conv<A, B> { (a: A): B }`) is the function type, as one that is
// no generic is (#2016): an arrow given for `Conv<A, B>` had no type for its parameter, and with the types written,
// `xs.map(f)` of it crashed.
interface Conv<A, B> {
    (a: A): B;
}

function apply<A, B>(xs: A[], f: Conv<A, B>): B[] {
    const result: B[] = [];
    for (const x of xs) {
        result.push(f(x));
    }

    return result;
}

interface Other {
    k: number;
}

// (an interface among the type arguments of a part of an intersection: the part stays the interface)
type Tagged = Conv<Other, string> & { tag: string };

function tagOf(t: Tagged) {
    return t.tag;
}

function call1<A, B>(x: A, f: Conv<A, B>): B {
    return f(x);
}

function main() {
    const named = apply([1, 2], x => "n" + x);
    assert(named.length == 2 && named[0] == "n1" && named[1] == "n2", "parameter type from the interface");
    const typed = apply([3], (x: number) => x * 2);
    assert(typed[0] == 6, "typed parameter");
    const explicit = apply<number, string>([4], x => "e" + x);
    assert(explicit[0] == "e4", "type arguments given");
    assert(call1(5, (n: number) => n > 4), "a call of it");
    const c: Conv<number, string> = (x: number) => "c" + x;
    assert(c(7) == "c7", "a variable of it");
    const o: Conv<Other, string> = (x: Other) => "k" + x.k;
    assert(o({ k: 2 }) == "k2", "of an interface");
    print("done.");
}
