// type parameters told by the other arguments, callbacks as defaults (#3006, #3009, #3017)
const r_t5b3: Record<string, number[]> = { a: [1, 2] }; const q_t5b3: Record<string, number> = Object.fromEntries(Object.entries(r_t5b3).map(([k, v]) => [k, v.length])); console.log(JSON.stringify(q_t5b3));
console.log("--");
const mv_t5c4 = <B>(b: B) => (r: Record<string, B>): number => Object.keys(r).length; const h_t5c4 = mv_t5c4("s"); console.log(h_t5c4({ a: "b" }));
console.log("--");
const a_t5e1 = (x: number, k: (x: number) => number = Number) => k(x); console.log(a_t5e1(3));
console.log("--");
function a_t5e2<T>(x: T, k: (x: T) => number = Number): number { return k(x); } console.log(a_t5e2(3));
console.log("--");
function a_t5e3<T>(x: T, k: (x: T) => string = String): string { return k(x); } console.log(a_t5e3(3), a_t5e3("s"), a_t5e3({ q: 1 }, (o) => "" + o.q));
console.log("--");
console.log("done.");
