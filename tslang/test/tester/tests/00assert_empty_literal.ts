// `{} as T` where T has an optional member (#1581): that one is undefined, the rest have no value yet - 0, "", false, null.
// It was "field "d" can't be found in tuple '[]'", with no optional member it compiled.

class C {
    v = 1;
}

type Both = { x?: number } & { d: number };
type Mapped = { [k in "p" | "q"]?: C } & { d: C };

function inFunction() {
    const o = {} as { x?: number, s: string, b: boolean, l: number[], c: C, n: { k: number } };
    assert(o.x === undefined && o.s == "" && !o.b);
    assert(o.c == null && o.n == null);
    o.l = [1, 2];
    o.c = new C();
    return o;
}

function main() {
    const a = {} as { x?: number, d: number };
    assert(a.x === undefined && a.d == 0);

    const b = { a: {} } as { a: Both };
    assert(b.a.x === undefined && b.a.d == 0);

    const c = <{ a: Mapped }>({ a: {} });
    assert(c.a.p === undefined && c.a.d == null);

    const l = [{}, {}] as { x?: number, d: number }[];
    l[1].d = 5;
    assert(l[0].d == 0 && l[1].d == 5 && l[1].x === undefined);

    const o = inFunction();
    assert(o.l.length == 2 && o.c.v == 1);
    print("done.");
}
