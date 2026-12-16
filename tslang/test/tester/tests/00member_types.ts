// The type of a method read from an interface, a type literal or a class is a function without `this` (#1586); an interface in
// an intersection with a member of another type (#1587); an arrow typed by Readonly<T> of the T inferred (#1590).

interface P {
    c(n: number): number;
    f: (n: number) => number;
    d: string;
}

type T1 = { c: P["c"] };
type T2 = { [K in "c" | "f"]: P[K] };
type T3 = Pick<P, "c">;
type T4 = Omit<P, "d">;
type L = { m(n: number): number };

class K {
    m(n: number): number {
        return n;
    }
}

interface Wide {
    a: string | number;
    m(): number;
}

interface Wider extends Wide {
    b: string;
}

type Narrow = Wider & { a: number, z?: number };

class C {
    a: number = 4;
    b: string = "q";
    m(): number {
        return this.a;
    }
}

interface Base {
    a: { p: number };
}

type Deep = Base & { a: { q: number } };

interface Props {
    c?: (n: number) => void;
    k?: string;
}

type RO<T> = { readonly [K in keyof T]: T[K] };

let seen = 0;

function take<T extends Props>(i: { props: RO<T> }): void {
    seen++;
}

function call<T>(i: RO<T>): RO<T> {
    return i;
}

function memberTypes() {
    const t1: T1 = { c: (n: number) => n + 1 };
    assert(t1.c(4) == 5);
    const t2: T2 = { c: (n: number) => n + 1, f: (n: number) => n + 2 };
    assert(t2.c(4) == 5 && t2.f(4) == 6);
    const t3: T3 = { c: (n: number) => n + 1 };
    assert(t3.c(4) == 5);
    const t4: T4 = { c: (n: number) => n + 1, f: (n: number) => n + 2 };
    assert(t4.c(4) == 5 && t4.f(4) == 6);
    const f1: L["m"] = (n: number) => n + 1;
    assert(f1(4) == 5);
    const f2: K["m"] = (n: number) => n + 1;
    assert(f2(4) == 5);
}

function intersections() {
    const x: Narrow = { a: 1, b: "s", m() { return 7; } };
    const n: number = x.a;
    assert(n == 1 && x.b == "s" && x.m() == 7 && x.z === undefined);
    const c: Narrow = new C();
    assert(c.m() == 4 && c.a + 1 == 5 && c.z === undefined);
    const d: Deep = { a: { p: 1, q: 2 } };
    assert(d.a.p + d.a.q == 3);
}

function main() {
    memberTypes();
    intersections();
    take({ props: { k: "s" } });
    assert(seen == 1);
    const r = call({ c: (x: number) => x + 1 });
    assert(r.c(4) == 5);
    print("done.");
}
