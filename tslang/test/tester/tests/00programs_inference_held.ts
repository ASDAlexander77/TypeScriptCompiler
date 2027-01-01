// ...those -mm=own refuses: type parameters told by the other arguments, callbacks as defaults (#3006, #3009, #3017)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class Box_t5c5<T> { constructor(public v: T) {} } const mv_t5c5 = <B>(b: B) => (r: number): Box_t5c5<B> => new Box_t5c5<B>(b); const h_t5c5 = mv_t5c5("s"); note(h_t5c5(1).v);
check("t5c5", "s|");

type K_t5g1 = { n: number; t: "a" | "b" }; function p_t5g1<A, B>(f: (a: A) => B, a: A): B { return f(a); } const s_t5g1: string = "zz"; note(p_t5g1((x: K_t5g1) => x.t, { n: 1, t: s_t5g1 }));
check("t5g1", "zz|");

type K_t5g2 = { n: number; t: "a" | "b" }; function p_t5g2<A, B>(f: (a: A) => B, a: A): B { return f(a); } note(p_t5g2((x: K_t5g2) => x.t, { n: 1, t: "q" }));
check("t5g2", "q|");

print("done.");
