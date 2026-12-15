// #1503: an arrow in an object literal given to a generic call is a method of the literal where the call's type is
// inferred, and stays one where the literal is made for that type: made a closure there, each of its parameters read
// the argument before its own, with no error
function same<M>(m: M): M { return m; }

function run<M extends { c: (n: number) => number }>(m: M): number { return m.c(7); }

function handlers<M extends Record<string, (ctx: any, max: any) => unknown>>(m: M): string { return "handlers"; }

function pair<A, B>(a: A, b: B): B { return b; }

function main() {
    const typed = same({ c: (max: number) => max + 1 });
    assert(typed.c(7) == 8, "typed parameter");

    const two = same({ c: (a: number, b: string) => b + a, d: (s: string) => s + "!" });
    assert(two.c(1, "x") == "x1" && two.d("y") == "y!", "two members, two parameters");

    const defaulted = same({ c: (max = 3) => max * 2 });
    assert(defaulted.c() == 6 && defaulted.c(5) == 10, "default");

    const optional = same({ c: (max?: number) => max === undefined ? -1 : max });
    assert(optional.c() == -1 && optional.c(4) == 4, "optional");

    let base = 100;
    const capturing = same({ c: (n: number) => base + n });
    assert(capturing.c(7) == 107, "a captured local");

    assert(run({ c: (n: number) => n * 3 }) == 21, "called in the generic");
    assert(handlers({ limit: (ctx, max = 3) => { } }) == "handlers", "constraint with any");

    const second = pair(1, { c: (n: number) => n - 1 });
    assert(second.c(7) == 6, "second type parameter");

    const nested = same({ in: { c: (n: number) => n + 2 } });
    assert(nested.in.c(7) == 9, "nested literal");

    const method = same({ k: 5, m(n: number) { return this.k + n; }, c: (n: number) => n });
    assert(method.m(7) == 12 && method.c(7) == 7, "beside a method");

    print("done.");
}
