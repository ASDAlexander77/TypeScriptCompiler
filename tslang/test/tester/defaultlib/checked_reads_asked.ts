// --check-reads: an element asked about by `??` or `?.` is undefined outside the array; read otherwise it is a RangeError
interface P { a: number[] | null; b?: string[] }
class C {
    s: string;
    constructor(s: string) { this.s = s; }
    up() { return this.s.toUpperCase(); }
}

const p: P = { a: [1], b: ["q"] };
const q: P = { a: null };
let i = 2;
console.log(p.a?.[i] ?? 8, q.a?.[0] ?? 7, p.b?.[i] ?? "z", p.b?.[0] ?? "z", q.b?.[0] ?? "y");

const nulls: (string | null)[] = [null, "x"];
console.log(nulls[0] ?? "n", nulls[1] ?? "n", nulls[i] ?? "out");
const mixed: (string | number)[] = [1, "s"];
console.log(mixed[i] ?? "none", mixed[0] ?? 0, mixed[1] ?? 0);
const maybe: (number | undefined)[] = [undefined, 2];
console.log(maybe[i] ?? 1, maybe[0] ?? 3, maybe[1] ?? 4);
const pairs: [number, string][] = [[1, "o"]];
console.log(pairs[i]?.[1] ?? "none", pairs[0]?.[1]);
const cs = [new C("x" + 1)];
console.log(cs[i]?.up() ?? "no", cs[0]?.up());
const rows: Record<string, number[]> = { a: [1] };
console.log(rows["a"]?.[3] ?? -1, rows["b"]?.[0] ?? -2, rows["a"]?.[0]);
const objects = [{ n: 1, inc() { this.n++; return this.n; } }];
objects[0]?.inc();
console.log(objects[0].n, objects[i]?.inc());

function thrown(f: () => void) {
    try {
        f();
        return "no error";
    } catch (e) {
        return e instanceof RangeError ? e.message : "another error";
    }
}
console.log(thrown(() => { console.log(maybe[i]); }));
console.log(thrown(() => { let xs = [1]; console.log(xs[i] + 1); }));
// (a number is never nullish: what was read is not used)
console.log(thrown(() => { let xs = [1]; xs[i] ??= 4; }));
console.log(thrown(() => { let xs = [1]; xs[0] ??= 4; xs[1] = 5; console.log(xs.join()); }));
print("done.");
