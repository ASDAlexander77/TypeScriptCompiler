// Every kind of value taken along every route to another static type (an any, a union, a Record, a Map, a generic, a
// destructuring, a promise ...), then read, and written through where it is an object: what the first holder shows, as Node
// prints it (#2394, #2396-#2399). One function per value and route. Not here: writes to a tuple's elements (#2395).
interface P { a: number; b?: string }
interface Q { p: P; l: number[] }
class C { constructor(public n: number, public s: string) {} m() { return this.s + this.n; } }
type Sh = { k: "a"; x: number } | { k: "b"; y: string };

function ints_any() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: any = v; const r = w as T;
    console.log("ints any", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_any_anno() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: any = v; const r: T = w;
    console.log("ints any_anno", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_unknown() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: unknown = v; const r = w as T;
    console.log("ints unknown", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_any_field() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: any = { f: v }; const r = w.f as T;
    console.log("ints any_field", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_any_arr() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: any[] = [v]; const r = w[0] as T;
    console.log("ints any_arr", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_orNull() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: T | null = v as T | null; const r = w!;
    console.log("ints orNull", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_orUndef() {
    type T = number[];
    const v: T = [1, 2, 3];
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("ints orUndef", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_union() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("ints union", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_recUndef() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("ints recUndef", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_recAsRec() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("ints recAsRec", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_mapAny() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("ints mapAny", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_arrOpt() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("ints arrOpt", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_generic() {
    type T = number[];
    const v: T = [1, 2, 3];
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("ints generic", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_genField() {
    type T = number[];
    const v: T = [1, 2, 3];
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("ints genField", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_genAny() {
    type T = number[];
    const v: T = [1, 2, 3];
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("ints genAny", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_spread() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("ints spread", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_destr() {
    type T = number[];
    const v: T = [1, 2, 3];
    const { f: r } = { f: v };
    console.log("ints destr", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

async function ints_promise() {
    type T = number[];
    const v: T = [1, 2, 3];
    const r = await Promise.resolve(v);
    console.log("ints promise", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_cond() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("ints cond", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function ints_entries() {
    type T = number[];
    const v: T = [1, 2, 3];
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("ints entries", r.length + r.map(e => e / 2).join());
    r.push(7.5);
    console.log("written", v.length + v.map(e => e / 2).join());
}

function strs_any() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: any = v; const r = w as T;
    console.log("strs any", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_any_anno() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: any = v; const r: T = w;
    console.log("strs any_anno", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_unknown() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: unknown = v; const r = w as T;
    console.log("strs unknown", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_any_field() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: any = { f: v }; const r = w.f as T;
    console.log("strs any_field", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_any_arr() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: any[] = [v]; const r = w[0] as T;
    console.log("strs any_arr", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_orNull() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: T | null = v as T | null; const r = w!;
    console.log("strs orNull", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_orUndef() {
    type T = string[];
    const v: T = ["a", "b"];
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("strs orUndef", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_union() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("strs union", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_recUndef() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("strs recUndef", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_recAsRec() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("strs recAsRec", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_mapAny() {
    type T = string[];
    const v: T = ["a", "b"];
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("strs mapAny", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_arrOpt() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("strs arrOpt", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_generic() {
    type T = string[];
    const v: T = ["a", "b"];
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("strs generic", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_genField() {
    type T = string[];
    const v: T = ["a", "b"];
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("strs genField", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_genAny() {
    type T = string[];
    const v: T = ["a", "b"];
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("strs genAny", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_spread() {
    type T = string[];
    const v: T = ["a", "b"];
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("strs spread", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_destr() {
    type T = string[];
    const v: T = ["a", "b"];
    const { f: r } = { f: v };
    console.log("strs destr", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

async function strs_promise() {
    type T = string[];
    const v: T = ["a", "b"];
    const r = await Promise.resolve(v);
    console.log("strs promise", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_cond() {
    type T = string[];
    const v: T = ["a", "b"];
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("strs cond", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function strs_entries() {
    type T = string[];
    const v: T = ["a", "b"];
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("strs entries", r.join("-") + r.length);
    r[0] = "zz";
    console.log("written", v.join("-") + v.length);
}

function rows_any() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: any = v; const r = w as T;
    console.log("rows any", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_any_anno() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: any = v; const r: T = w;
    console.log("rows any_anno", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_unknown() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: unknown = v; const r = w as T;
    console.log("rows unknown", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_any_field() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: any = { f: v }; const r = w.f as T;
    console.log("rows any_field", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_any_arr() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: any[] = [v]; const r = w[0] as T;
    console.log("rows any_arr", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_orNull() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: T | null = v as T | null; const r = w!;
    console.log("rows orNull", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_orUndef() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("rows orUndef", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_union() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("rows union", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_recUndef() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("rows recUndef", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_recAsRec() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("rows recAsRec", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_mapAny() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("rows mapAny", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_arrOpt() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("rows arrOpt", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_generic() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("rows generic", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_genField() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("rows genField", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_genAny() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("rows genAny", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_spread() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("rows spread", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_destr() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const { f: r } = { f: v };
    console.log("rows destr", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

async function rows_promise() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const r = await Promise.resolve(v);
    console.log("rows promise", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_cond() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("rows cond", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function rows_entries() {
    type T = number[][];
    const v: T = [[1, 2], [3]];
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("rows entries", r[0][1] / 4 + r[1].length);
    r[1].push(9);
    console.log("written", v[0][1] / 4 + v[1].length);
}

function obj_any() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: any = v; const r = w as T;
    console.log("obj any", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_any_anno() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: any = v; const r: T = w;
    console.log("obj any_anno", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_unknown() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: unknown = v; const r = w as T;
    console.log("obj unknown", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_any_field() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: any = { f: v }; const r = w.f as T;
    console.log("obj any_field", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_any_arr() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: any[] = [v]; const r = w[0] as T;
    console.log("obj any_arr", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_orNull() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: T | null = v as T | null; const r = w!;
    console.log("obj orNull", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_orUndef() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("obj orUndef", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_union() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("obj union", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_recUndef() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("obj recUndef", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_recAsRec() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("obj recAsRec", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_mapAny() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("obj mapAny", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_arrOpt() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("obj arrOpt", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_generic() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("obj generic", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_genField() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("obj genField", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_genAny() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("obj genAny", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_spread() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("obj spread", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_destr() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const { f: r } = { f: v };
    console.log("obj destr", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

async function obj_promise() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const r = await Promise.resolve(v);
    console.log("obj promise", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_cond() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("obj cond", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function obj_entries() {
    type T = { a: number; b: string };
    const v: T = { a: 1, b: "s" };
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("obj entries", r.a / 2 + r.b);
    r.a = 2.5;
    console.log("written", v.a / 2 + v.b);
}

function opt_any() {
    type T = P;
    const v: T = { a: 1 };
    const w: any = v; const r = w as T;
    console.log("opt any", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_any_anno() {
    type T = P;
    const v: T = { a: 1 };
    const w: any = v; const r: T = w;
    console.log("opt any_anno", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_unknown() {
    type T = P;
    const v: T = { a: 1 };
    const w: unknown = v; const r = w as T;
    console.log("opt unknown", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_any_field() {
    type T = P;
    const v: T = { a: 1 };
    const w: any = { f: v }; const r = w.f as T;
    console.log("opt any_field", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_any_arr() {
    type T = P;
    const v: T = { a: 1 };
    const w: any[] = [v]; const r = w[0] as T;
    console.log("opt any_arr", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_orNull() {
    type T = P;
    const v: T = { a: 1 };
    const w: T | null = v as T | null; const r = w!;
    console.log("opt orNull", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_orUndef() {
    type T = P;
    const v: T = { a: 1 };
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("opt orUndef", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_union() {
    type T = P;
    const v: T = { a: 1 };
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("opt union", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_recUndef() {
    type T = P;
    const v: T = { a: 1 };
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("opt recUndef", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_recAsRec() {
    type T = P;
    const v: T = { a: 1 };
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("opt recAsRec", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_mapAny() {
    type T = P;
    const v: T = { a: 1 };
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("opt mapAny", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_arrOpt() {
    type T = P;
    const v: T = { a: 1 };
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("opt arrOpt", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_generic() {
    type T = P;
    const v: T = { a: 1 };
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("opt generic", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_genField() {
    type T = P;
    const v: T = { a: 1 };
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("opt genField", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_genAny() {
    type T = P;
    const v: T = { a: 1 };
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("opt genAny", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_spread() {
    type T = P;
    const v: T = { a: 1 };
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("opt spread", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_destr() {
    type T = P;
    const v: T = { a: 1 };
    const { f: r } = { f: v };
    console.log("opt destr", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

async function opt_promise() {
    type T = P;
    const v: T = { a: 1 };
    const r = await Promise.resolve(v);
    console.log("opt promise", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_cond() {
    type T = P;
    const v: T = { a: 1 };
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("opt cond", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function opt_entries() {
    type T = P;
    const v: T = { a: 1 };
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("opt entries", r.a / 2 + "" + r.b);
    r.b = "new";
    console.log("written", v.a / 2 + "" + v.b);
}

function nest_any() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: any = v; const r = w as T;
    console.log("nest any", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_any_anno() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: any = v; const r: T = w;
    console.log("nest any_anno", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_unknown() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: unknown = v; const r = w as T;
    console.log("nest unknown", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_any_field() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: any = { f: v }; const r = w.f as T;
    console.log("nest any_field", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_any_arr() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: any[] = [v]; const r = w[0] as T;
    console.log("nest any_arr", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_orNull() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: T | null = v as T | null; const r = w!;
    console.log("nest orNull", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_orUndef() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("nest orUndef", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_union() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("nest union", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_recUndef() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("nest recUndef", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_recAsRec() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("nest recAsRec", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_mapAny() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("nest mapAny", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_arrOpt() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("nest arrOpt", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_generic() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("nest generic", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_genField() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("nest genField", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_genAny() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("nest genAny", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_spread() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("nest spread", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_destr() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const { f: r } = { f: v };
    console.log("nest destr", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

async function nest_promise() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const r = await Promise.resolve(v);
    console.log("nest promise", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_cond() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("nest cond", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function nest_entries() {
    type T = Q;
    const v: T = { p: { a: 1 }, l: [1] };
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("nest entries", r.p.a / 2 + "" + r.l.length);
    r.p.a = 3.5;
    console.log("written", v.p.a / 2 + "" + v.l.length);
}

function objs_any() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: any = v; const r = w as T;
    console.log("objs any", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_any_anno() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: any = v; const r: T = w;
    console.log("objs any_anno", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_unknown() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: unknown = v; const r = w as T;
    console.log("objs unknown", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_any_field() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: any = { f: v }; const r = w.f as T;
    console.log("objs any_field", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_any_arr() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: any[] = [v]; const r = w[0] as T;
    console.log("objs any_arr", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_orNull() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: T | null = v as T | null; const r = w!;
    console.log("objs orNull", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_orUndef() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("objs orUndef", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_union() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("objs union", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_recUndef() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("objs recUndef", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_recAsRec() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("objs recAsRec", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_mapAny() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("objs mapAny", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_arrOpt() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("objs arrOpt", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_generic() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("objs generic", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_genField() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("objs genField", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_genAny() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("objs genAny", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_spread() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("objs spread", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_destr() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const { f: r } = { f: v };
    console.log("objs destr", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

async function objs_promise() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const r = await Promise.resolve(v);
    console.log("objs promise", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_cond() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("objs cond", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function objs_entries() {
    type T = P[];
    const v: T = [{ a: 1 }, { a: 2, b: "q" }];
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("objs entries", r.map(e => e.a / 2 + "" + e.b).join());
    r[0].b = "w";
    console.log("written", v.map(e => e.a / 2 + "" + e.b).join());
}

function tuple_any() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: any = v; const r = w as T;
    console.log("tuple any", r[0] / 2 + r[1]);
}

function tuple_any_anno() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: any = v; const r: T = w;
    console.log("tuple any_anno", r[0] / 2 + r[1]);
}

function tuple_unknown() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: unknown = v; const r = w as T;
    console.log("tuple unknown", r[0] / 2 + r[1]);
}

function tuple_any_field() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: any = { f: v }; const r = w.f as T;
    console.log("tuple any_field", r[0] / 2 + r[1]);
}

function tuple_any_arr() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: any[] = [v]; const r = w[0] as T;
    console.log("tuple any_arr", r[0] / 2 + r[1]);
}

function tuple_orNull() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: T | null = v as T | null; const r = w!;
    console.log("tuple orNull", r[0] / 2 + r[1]);
}

function tuple_orUndef() {
    type T = [number, string];
    const v: T = [1, "t"];
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("tuple orUndef", r[0] / 2 + r[1]);
}

function tuple_union() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("tuple union", r[0] / 2 + r[1]);
}

function tuple_recUndef() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("tuple recUndef", r[0] / 2 + r[1]);
}

function tuple_recAsRec() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("tuple recAsRec", r[0] / 2 + r[1]);
}

function tuple_mapAny() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("tuple mapAny", r[0] / 2 + r[1]);
}

function tuple_arrOpt() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("tuple arrOpt", r[0] / 2 + r[1]);
}

function tuple_generic() {
    type T = [number, string];
    const v: T = [1, "t"];
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("tuple generic", r[0] / 2 + r[1]);
}

function tuple_genField() {
    type T = [number, string];
    const v: T = [1, "t"];
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("tuple genField", r[0] / 2 + r[1]);
}

function tuple_genAny() {
    type T = [number, string];
    const v: T = [1, "t"];
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("tuple genAny", r[0] / 2 + r[1]);
}

function tuple_spread() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("tuple spread", r[0] / 2 + r[1]);
}

function tuple_destr() {
    type T = [number, string];
    const v: T = [1, "t"];
    const { f: r } = { f: v };
    console.log("tuple destr", r[0] / 2 + r[1]);
}

async function tuple_promise() {
    type T = [number, string];
    const v: T = [1, "t"];
    const r = await Promise.resolve(v);
    console.log("tuple promise", r[0] / 2 + r[1]);
}

function tuple_cond() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("tuple cond", r[0] / 2 + r[1]);
}

function tuple_entries() {
    type T = [number, string];
    const v: T = [1, "t"];
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("tuple entries", r[0] / 2 + r[1]);
}

async function all() {
    ints_any();
    ints_any_anno();
    ints_unknown();
    ints_any_field();
    ints_any_arr();
    ints_orNull();
    ints_orUndef();
    ints_union();
    ints_recUndef();
    ints_recAsRec();
    ints_mapAny();
    ints_arrOpt();
    ints_generic();
    ints_genField();
    ints_genAny();
    ints_spread();
    ints_destr();
    await ints_promise();
    ints_cond();
    ints_entries();
    strs_any();
    strs_any_anno();
    strs_unknown();
    strs_any_field();
    strs_any_arr();
    strs_orNull();
    strs_orUndef();
    strs_union();
    strs_recUndef();
    strs_recAsRec();
    strs_mapAny();
    strs_arrOpt();
    strs_generic();
    strs_genField();
    strs_genAny();
    strs_spread();
    strs_destr();
    await strs_promise();
    strs_cond();
    strs_entries();
    rows_any();
    rows_any_anno();
    rows_unknown();
    rows_any_field();
    rows_any_arr();
    rows_orNull();
    rows_orUndef();
    rows_union();
    rows_recUndef();
    rows_recAsRec();
    rows_mapAny();
    rows_arrOpt();
    rows_generic();
    rows_genField();
    rows_genAny();
    rows_spread();
    rows_destr();
    await rows_promise();
    rows_cond();
    rows_entries();
    obj_any();
    obj_any_anno();
    obj_unknown();
    obj_any_field();
    obj_any_arr();
    obj_orNull();
    obj_orUndef();
    obj_union();
    obj_recUndef();
    obj_recAsRec();
    obj_mapAny();
    obj_arrOpt();
    obj_generic();
    obj_genField();
    obj_genAny();
    obj_spread();
    obj_destr();
    await obj_promise();
    obj_cond();
    obj_entries();
    opt_any();
    opt_any_anno();
    opt_unknown();
    opt_any_field();
    opt_any_arr();
    opt_orNull();
    opt_orUndef();
    opt_union();
    opt_recUndef();
    opt_recAsRec();
    opt_mapAny();
    opt_arrOpt();
    opt_generic();
    opt_genField();
    opt_genAny();
    opt_spread();
    opt_destr();
    await opt_promise();
    opt_cond();
    opt_entries();
    nest_any();
    nest_any_anno();
    nest_unknown();
    nest_any_field();
    nest_any_arr();
    nest_orNull();
    nest_orUndef();
    nest_union();
    nest_recUndef();
    nest_recAsRec();
    nest_mapAny();
    nest_arrOpt();
    nest_generic();
    nest_genField();
    nest_genAny();
    nest_spread();
    nest_destr();
    await nest_promise();
    nest_cond();
    nest_entries();
    objs_any();
    objs_any_anno();
    objs_unknown();
    objs_any_field();
    objs_any_arr();
    objs_orNull();
    objs_orUndef();
    objs_union();
    objs_recUndef();
    objs_recAsRec();
    objs_mapAny();
    objs_arrOpt();
    objs_generic();
    objs_genField();
    objs_genAny();
    objs_spread();
    objs_destr();
    await objs_promise();
    objs_cond();
    objs_entries();
    tuple_any();
    tuple_any_anno();
    tuple_unknown();
    tuple_any_field();
    tuple_any_arr();
    tuple_orNull();
    tuple_orUndef();
    tuple_union();
    tuple_recUndef();
    tuple_recAsRec();
    tuple_mapAny();
    tuple_arrOpt();
    tuple_generic();
    tuple_genField();
    tuple_genAny();
    tuple_spread();
    tuple_destr();
    await tuple_promise();
    tuple_cond();
    tuple_entries();
    console.log("done.");
}

all();
