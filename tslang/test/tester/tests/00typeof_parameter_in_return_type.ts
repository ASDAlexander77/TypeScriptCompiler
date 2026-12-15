// GitHub #1444: `typeof` of a parameter in the function's own return type. A generic function's instance worked its
// return type out again without the parameters as names ("can't resolve name: a"); so did a body's discovery.
function g<T>(a: T): { a: typeof a } {
    return { a: a };
}

function h(a: number): { a: typeof a } {
    return { a: a };
}

function pair<T>(a: T, b: string): { a: typeof a; b: typeof b } {
    return { a: a, b: b };
}

function same<T>(a: T): typeof a {
    return a;
}

class Box {
    get<T>(v: T): { v: typeof v } {
        return { v: v };
    }
}

function main() {
    let n: number = g(2).a;
    assert(n == 2, "generic");
    assert(g("s").a == "s", "generic, a string");
    assert(h(3).a == 3, "not generic");
    const p = pair(4, "x");
    assert(p.a == 4 && p.b == "x", "two parameters");
    assert(same(5) == 5, "the parameter's type itself");
    assert(new Box().get(6).v == 6, "a method");
    print("done.");
}
