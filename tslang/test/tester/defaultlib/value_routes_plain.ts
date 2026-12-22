// Every kind of value taken along every route to another static type (an any, a union, a Record, a Map, a generic, a
// destructuring, a promise ...), then read, and written through where it is an object: what the first holder shows, as Node
// prints it (#2394, #2396-#2399). One function per value and route. Not here: writes to a tuple's elements (#2395).
interface P { a: number; b?: string }
interface Q { p: P; l: number[] }
class C { constructor(public n: number, public s: string) {} m() { return this.s + this.n; } }
type Sh = { k: "a"; x: number } | { k: "b"; y: string };

function int_any() {
    type T = number;
    const v: T = 5;
    const w: any = v; const r = w as T;
    console.log("int any", r + 0.5);
}

function int_any_anno() {
    type T = number;
    const v: T = 5;
    const w: any = v; const r: T = w;
    console.log("int any_anno", r + 0.5);
}

function int_unknown() {
    type T = number;
    const v: T = 5;
    const w: unknown = v; const r = w as T;
    console.log("int unknown", r + 0.5);
}

function int_any_field() {
    type T = number;
    const v: T = 5;
    const w: any = { f: v }; const r = w.f as T;
    console.log("int any_field", r + 0.5);
}

function int_any_arr() {
    type T = number;
    const v: T = 5;
    const w: any[] = [v]; const r = w[0] as T;
    console.log("int any_arr", r + 0.5);
}

function int_orNull() {
    type T = number;
    const v: T = 5;
    const w: T | null = v as T | null; const r = w!;
    console.log("int orNull", r + 0.5);
}

function int_orUndef() {
    type T = number;
    const v: T = 5;
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("int orUndef", r + 0.5);
}

function int_union() {
    type T = number;
    const v: T = 5;
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("int union", r + 0.5);
}

function int_recUndef() {
    type T = number;
    const v: T = 5;
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("int recUndef", r + 0.5);
}

function int_recAsRec() {
    type T = number;
    const v: T = 5;
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("int recAsRec", r + 0.5);
}

function int_mapAny() {
    type T = number;
    const v: T = 5;
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("int mapAny", r + 0.5);
}

function int_arrOpt() {
    type T = number;
    const v: T = 5;
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("int arrOpt", r + 0.5);
}

function int_generic() {
    type T = number;
    const v: T = 5;
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("int generic", r + 0.5);
}

function int_genField() {
    type T = number;
    const v: T = 5;
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("int genField", r + 0.5);
}

function int_genAny() {
    type T = number;
    const v: T = 5;
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("int genAny", r + 0.5);
}

function int_spread() {
    type T = number;
    const v: T = 5;
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("int spread", r + 0.5);
}

function int_destr() {
    type T = number;
    const v: T = 5;
    const { f: r } = { f: v };
    console.log("int destr", r + 0.5);
}

async function int_promise() {
    type T = number;
    const v: T = 5;
    const r = await Promise.resolve(v);
    console.log("int promise", r + 0.5);
}

function int_cond() {
    type T = number;
    const v: T = 5;
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("int cond", r + 0.5);
}

function int_entries() {
    type T = number;
    const v: T = 5;
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("int entries", r + 0.5);
}

function str_any() {
    type T = string;
    const v: T = "hi";
    const w: any = v; const r = w as T;
    console.log("str any", r.length + r);
}

function str_any_anno() {
    type T = string;
    const v: T = "hi";
    const w: any = v; const r: T = w;
    console.log("str any_anno", r.length + r);
}

function str_unknown() {
    type T = string;
    const v: T = "hi";
    const w: unknown = v; const r = w as T;
    console.log("str unknown", r.length + r);
}

function str_any_field() {
    type T = string;
    const v: T = "hi";
    const w: any = { f: v }; const r = w.f as T;
    console.log("str any_field", r.length + r);
}

function str_any_arr() {
    type T = string;
    const v: T = "hi";
    const w: any[] = [v]; const r = w[0] as T;
    console.log("str any_arr", r.length + r);
}

function str_orNull() {
    type T = string;
    const v: T = "hi";
    const w: T | null = v as T | null; const r = w!;
    console.log("str orNull", r.length + r);
}

function str_orUndef() {
    type T = string;
    const v: T = "hi";
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("str orUndef", r.length + r);
}

function str_union() {
    type T = string;
    const v: T = "hi";
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("str union", r.length + r);
}

function str_recUndef() {
    type T = string;
    const v: T = "hi";
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("str recUndef", r.length + r);
}

function str_recAsRec() {
    type T = string;
    const v: T = "hi";
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("str recAsRec", r.length + r);
}

function str_mapAny() {
    type T = string;
    const v: T = "hi";
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("str mapAny", r.length + r);
}

function str_arrOpt() {
    type T = string;
    const v: T = "hi";
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("str arrOpt", r.length + r);
}

function str_generic() {
    type T = string;
    const v: T = "hi";
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("str generic", r.length + r);
}

function str_genField() {
    type T = string;
    const v: T = "hi";
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("str genField", r.length + r);
}

function str_genAny() {
    type T = string;
    const v: T = "hi";
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("str genAny", r.length + r);
}

function str_spread() {
    type T = string;
    const v: T = "hi";
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("str spread", r.length + r);
}

function str_destr() {
    type T = string;
    const v: T = "hi";
    const { f: r } = { f: v };
    console.log("str destr", r.length + r);
}

async function str_promise() {
    type T = string;
    const v: T = "hi";
    const r = await Promise.resolve(v);
    console.log("str promise", r.length + r);
}

function str_cond() {
    type T = string;
    const v: T = "hi";
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("str cond", r.length + r);
}

function str_entries() {
    type T = string;
    const v: T = "hi";
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("str entries", r.length + r);
}

function bool_any() {
    type T = boolean;
    const v: T = true;
    const w: any = v; const r = w as T;
    console.log("bool any", r ? "y" : "n");
}

function bool_any_anno() {
    type T = boolean;
    const v: T = true;
    const w: any = v; const r: T = w;
    console.log("bool any_anno", r ? "y" : "n");
}

function bool_unknown() {
    type T = boolean;
    const v: T = true;
    const w: unknown = v; const r = w as T;
    console.log("bool unknown", r ? "y" : "n");
}

function bool_any_field() {
    type T = boolean;
    const v: T = true;
    const w: any = { f: v }; const r = w.f as T;
    console.log("bool any_field", r ? "y" : "n");
}

function bool_any_arr() {
    type T = boolean;
    const v: T = true;
    const w: any[] = [v]; const r = w[0] as T;
    console.log("bool any_arr", r ? "y" : "n");
}

function bool_orNull() {
    type T = boolean;
    const v: T = true;
    const w: T | null = v as T | null; const r = w!;
    console.log("bool orNull", r ? "y" : "n");
}

function bool_orUndef() {
    type T = boolean;
    const v: T = true;
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("bool orUndef", r ? "y" : "n");
}

function bool_union() {
    type T = boolean;
    const v: T = true;
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("bool union", r ? "y" : "n");
}

function bool_recUndef() {
    type T = boolean;
    const v: T = true;
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("bool recUndef", r ? "y" : "n");
}

function bool_recAsRec() {
    type T = boolean;
    const v: T = true;
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("bool recAsRec", r ? "y" : "n");
}

function bool_mapAny() {
    type T = boolean;
    const v: T = true;
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("bool mapAny", r ? "y" : "n");
}

function bool_arrOpt() {
    type T = boolean;
    const v: T = true;
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("bool arrOpt", r ? "y" : "n");
}

function bool_generic() {
    type T = boolean;
    const v: T = true;
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("bool generic", r ? "y" : "n");
}

function bool_genField() {
    type T = boolean;
    const v: T = true;
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("bool genField", r ? "y" : "n");
}

function bool_genAny() {
    type T = boolean;
    const v: T = true;
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("bool genAny", r ? "y" : "n");
}

function bool_spread() {
    type T = boolean;
    const v: T = true;
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("bool spread", r ? "y" : "n");
}

function bool_destr() {
    type T = boolean;
    const v: T = true;
    const { f: r } = { f: v };
    console.log("bool destr", r ? "y" : "n");
}

async function bool_promise() {
    type T = boolean;
    const v: T = true;
    const r = await Promise.resolve(v);
    console.log("bool promise", r ? "y" : "n");
}

function bool_cond() {
    type T = boolean;
    const v: T = true;
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("bool cond", r ? "y" : "n");
}

function bool_entries() {
    type T = boolean;
    const v: T = true;
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("bool entries", r ? "y" : "n");
}

function fn_any() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: any = v; const r = w as T;
    console.log("fn any", r(1.5));
}

function fn_any_anno() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: any = v; const r: T = w;
    console.log("fn any_anno", r(1.5));
}

function fn_unknown() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: unknown = v; const r = w as T;
    console.log("fn unknown", r(1.5));
}

function fn_any_field() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: any = { f: v }; const r = w.f as T;
    console.log("fn any_field", r(1.5));
}

function fn_any_arr() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: any[] = [v]; const r = w[0] as T;
    console.log("fn any_arr", r(1.5));
}

function fn_orNull() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: T | null = v as T | null; const r = w!;
    console.log("fn orNull", r(1.5));
}

function fn_orUndef() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("fn orUndef", r(1.5));
}

function fn_union() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("fn union", r(1.5));
}

function fn_recUndef() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("fn recUndef", r(1.5));
}

function fn_recAsRec() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("fn recAsRec", r(1.5));
}

function fn_mapAny() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("fn mapAny", r(1.5));
}

function fn_arrOpt() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("fn arrOpt", r(1.5));
}

function fn_generic() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("fn generic", r(1.5));
}

function fn_genField() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("fn genField", r(1.5));
}

function fn_genAny() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("fn genAny", r(1.5));
}

function fn_spread() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("fn spread", r(1.5));
}

function fn_destr() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const { f: r } = { f: v };
    console.log("fn destr", r(1.5));
}

async function fn_promise() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const r = await Promise.resolve(v);
    console.log("fn promise", r(1.5));
}

function fn_cond() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("fn cond", r(1.5));
}

function fn_entries() {
    type T = (n: number) => number;
    const v: T = (n) => n * 2;
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("fn entries", r(1.5));
}

function map_any() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: any = v; const r = w as T;
    console.log("map any", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_any_anno() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: any = v; const r: T = w;
    console.log("map any_anno", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_unknown() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: unknown = v; const r = w as T;
    console.log("map unknown", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_any_field() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: any = { f: v }; const r = w.f as T;
    console.log("map any_field", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_any_arr() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: any[] = [v]; const r = w[0] as T;
    console.log("map any_arr", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_orNull() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: T | null = v as T | null; const r = w!;
    console.log("map orNull", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_orUndef() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("map orUndef", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_union() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("map union", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_recUndef() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("map recUndef", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_recAsRec() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("map recAsRec", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_mapAny() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("map mapAny", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_arrOpt() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("map arrOpt", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_generic() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("map generic", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_genField() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("map genField", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_genAny() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("map genAny", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_spread() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("map spread", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_destr() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const { f: r } = { f: v };
    console.log("map destr", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

async function map_promise() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const r = await Promise.resolve(v);
    console.log("map promise", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_cond() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("map cond", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function map_entries() {
    type T = Map<string, number>;
    const v: T = new Map([["k", 1]]);
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("map entries", (r.get("k") ?? 0) / 2 + "" + r.size);
    r.set("z", 2.5);
    console.log("written", (v.get("k") ?? 0) / 2 + "" + v.size);
}

function rec_any() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: any = v; const r = w as T;
    console.log("rec any", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_any_anno() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: any = v; const r: T = w;
    console.log("rec any_anno", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_unknown() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: unknown = v; const r = w as T;
    console.log("rec unknown", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_any_field() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: any = { f: v }; const r = w.f as T;
    console.log("rec any_field", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_any_arr() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: any[] = [v]; const r = w[0] as T;
    console.log("rec any_arr", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_orNull() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: T | null = v as T | null; const r = w!;
    console.log("rec orNull", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_orUndef() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("rec orUndef", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_union() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("rec union", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_recUndef() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("rec recUndef", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_recAsRec() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("rec recAsRec", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_mapAny() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("rec mapAny", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_arrOpt() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("rec arrOpt", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_generic() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("rec generic", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_genField() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("rec genField", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_genAny() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("rec genAny", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_spread() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("rec spread", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_destr() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const { f: r } = { f: v };
    console.log("rec destr", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

async function rec_promise() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const r = await Promise.resolve(v);
    console.log("rec promise", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_cond() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("rec cond", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function rec_entries() {
    type T = Record<string, number>;
    const v: T = { k: 1 };
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("rec entries", r["k"] / 2 + Object.keys(r).join());
    r["z"] = 2.5;
    console.log("written", v["k"] / 2 + Object.keys(v).join());
}

function shape_any() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: any = v; const r = w as T;
    console.log("shape any", r.k === "a" ? r.x / 2 : r.y);
}

function shape_any_anno() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: any = v; const r: T = w;
    console.log("shape any_anno", r.k === "a" ? r.x / 2 : r.y);
}

function shape_unknown() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: unknown = v; const r = w as T;
    console.log("shape unknown", r.k === "a" ? r.x / 2 : r.y);
}

function shape_any_field() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: any = { f: v }; const r = w.f as T;
    console.log("shape any_field", r.k === "a" ? r.x / 2 : r.y);
}

function shape_any_arr() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: any[] = [v]; const r = w[0] as T;
    console.log("shape any_arr", r.k === "a" ? r.x / 2 : r.y);
}

function shape_orNull() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: T | null = v as T | null; const r = w!;
    console.log("shape orNull", r.k === "a" ? r.x / 2 : r.y);
}

function shape_orUndef() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("shape orUndef", r.k === "a" ? r.x / 2 : r.y);
}

function shape_union() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("shape union", r.k === "a" ? r.x / 2 : r.y);
}

function shape_recUndef() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("shape recUndef", r.k === "a" ? r.x / 2 : r.y);
}

function shape_recAsRec() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("shape recAsRec", r.k === "a" ? r.x / 2 : r.y);
}

function shape_mapAny() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("shape mapAny", r.k === "a" ? r.x / 2 : r.y);
}

function shape_arrOpt() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("shape arrOpt", r.k === "a" ? r.x / 2 : r.y);
}

function shape_generic() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("shape generic", r.k === "a" ? r.x / 2 : r.y);
}

function shape_genField() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("shape genField", r.k === "a" ? r.x / 2 : r.y);
}

function shape_genAny() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("shape genAny", r.k === "a" ? r.x / 2 : r.y);
}

function shape_spread() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("shape spread", r.k === "a" ? r.x / 2 : r.y);
}

function shape_destr() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const { f: r } = { f: v };
    console.log("shape destr", r.k === "a" ? r.x / 2 : r.y);
}

async function shape_promise() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const r = await Promise.resolve(v);
    console.log("shape promise", r.k === "a" ? r.x / 2 : r.y);
}

function shape_cond() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("shape cond", r.k === "a" ? r.x / 2 : r.y);
}

function shape_entries() {
    type T = Sh;
    const v: T = { k: "a", x: 1 };
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("shape entries", r.k === "a" ? r.x / 2 : r.y);
}

function inst_any() {
    type T = C;
    const v: T = new C(4, "c");
    const w: any = v; const r = w as T;
    console.log("inst any", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_any_anno() {
    type T = C;
    const v: T = new C(4, "c");
    const w: any = v; const r: T = w;
    console.log("inst any_anno", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_unknown() {
    type T = C;
    const v: T = new C(4, "c");
    const w: unknown = v; const r = w as T;
    console.log("inst unknown", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_any_field() {
    type T = C;
    const v: T = new C(4, "c");
    const w: any = { f: v }; const r = w.f as T;
    console.log("inst any_field", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_any_arr() {
    type T = C;
    const v: T = new C(4, "c");
    const w: any[] = [v]; const r = w[0] as T;
    console.log("inst any_arr", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_orNull() {
    type T = C;
    const v: T = new C(4, "c");
    const w: T | null = v as T | null; const r = w!;
    console.log("inst orNull", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_orUndef() {
    type T = C;
    const v: T = new C(4, "c");
    function o(t?: T) { return t; } const r = o(v)!;
    console.log("inst orUndef", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_union() {
    type T = C;
    const v: T = new C(4, "c");
    const w: T | Date = v as T | Date; const r = w as T;
    console.log("inst union", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_recUndef() {
    type T = C;
    const v: T = new C(4, "c");
    const w: Record<string, T | undefined> = { f: v }; const r = w["f"]!;
    console.log("inst recUndef", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_recAsRec() {
    type T = C;
    const v: T = new C(4, "c");
    const w: Record<string, T> = { f: v }; const u = w as Record<string, T | undefined>; const r = u["f"]!;
    console.log("inst recAsRec", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_mapAny() {
    type T = C;
    const v: T = new C(4, "c");
    const w = new Map<string, any>([["f", v]]); const r = w.get("f") as T;
    console.log("inst mapAny", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_arrOpt() {
    type T = C;
    const v: T = new C(4, "c");
    const w: (T | undefined)[] = [v, undefined]; const r = w[0]!;
    console.log("inst arrOpt", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_generic() {
    type T = C;
    const v: T = new C(4, "c");
    function id<A>(a: A): A { return a; } const r = id(v);
    console.log("inst generic", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_genField() {
    type T = C;
    const v: T = new C(4, "c");
    class B<A> { constructor(public f: A) {} } const r = new B<T>(v).f;
    console.log("inst genField", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_genAny() {
    type T = C;
    const v: T = new C(4, "c");
    class B<A> { constructor(public f: A) {} } const w: any = new B<T>(v); const r = w.f as T;
    console.log("inst genAny", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_spread() {
    type T = C;
    const v: T = new C(4, "c");
    const w = { ...{ f: v }, g: 1 }; const r = w.f;
    console.log("inst spread", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_destr() {
    type T = C;
    const v: T = new C(4, "c");
    const { f: r } = { f: v };
    console.log("inst destr", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

async function inst_promise() {
    type T = C;
    const v: T = new C(4, "c");
    const r = await Promise.resolve(v);
    console.log("inst promise", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_cond() {
    type T = C;
    const v: T = new C(4, "c");
    const w = Date.now() > 0 ? v : null; const r = w!;
    console.log("inst cond", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

function inst_entries() {
    type T = C;
    const v: T = new C(4, "c");
    const w: Record<string, T> = { f: v }; const r = Object.entries(w)[0][1];
    console.log("inst entries", r.m() + r.n / 8);
    r.n = 1.5;
    console.log("written", v.m() + v.n / 8);
}

async function all() {
    int_any();
    int_any_anno();
    int_unknown();
    int_any_field();
    int_any_arr();
    int_orNull();
    int_orUndef();
    int_union();
    int_recUndef();
    int_recAsRec();
    int_mapAny();
    int_arrOpt();
    int_generic();
    int_genField();
    int_genAny();
    int_spread();
    int_destr();
    await int_promise();
    int_cond();
    int_entries();
    str_any();
    str_any_anno();
    str_unknown();
    str_any_field();
    str_any_arr();
    str_orNull();
    str_orUndef();
    str_union();
    str_recUndef();
    str_recAsRec();
    str_mapAny();
    str_arrOpt();
    str_generic();
    str_genField();
    str_genAny();
    str_spread();
    str_destr();
    await str_promise();
    str_cond();
    str_entries();
    bool_any();
    bool_any_anno();
    bool_unknown();
    bool_any_field();
    bool_any_arr();
    bool_orNull();
    bool_orUndef();
    bool_union();
    bool_recUndef();
    bool_recAsRec();
    bool_mapAny();
    bool_arrOpt();
    bool_generic();
    bool_genField();
    bool_genAny();
    bool_spread();
    bool_destr();
    await bool_promise();
    bool_cond();
    bool_entries();
    fn_any();
    fn_any_anno();
    fn_unknown();
    fn_any_field();
    fn_any_arr();
    fn_orNull();
    fn_orUndef();
    fn_union();
    fn_recUndef();
    fn_recAsRec();
    fn_mapAny();
    fn_arrOpt();
    fn_generic();
    fn_genField();
    fn_genAny();
    fn_spread();
    fn_destr();
    await fn_promise();
    fn_cond();
    fn_entries();
    map_any();
    map_any_anno();
    map_unknown();
    map_any_field();
    map_any_arr();
    map_orNull();
    map_orUndef();
    map_union();
    map_recUndef();
    map_recAsRec();
    map_mapAny();
    map_arrOpt();
    map_generic();
    map_genField();
    map_genAny();
    map_spread();
    map_destr();
    await map_promise();
    map_cond();
    map_entries();
    rec_any();
    rec_any_anno();
    rec_unknown();
    rec_any_field();
    rec_any_arr();
    rec_orNull();
    rec_orUndef();
    rec_union();
    rec_recUndef();
    rec_recAsRec();
    rec_mapAny();
    rec_arrOpt();
    rec_generic();
    rec_genField();
    rec_genAny();
    rec_spread();
    rec_destr();
    await rec_promise();
    rec_cond();
    rec_entries();
    shape_any();
    shape_any_anno();
    shape_unknown();
    shape_any_field();
    shape_any_arr();
    shape_orNull();
    shape_orUndef();
    shape_union();
    shape_recUndef();
    shape_recAsRec();
    shape_mapAny();
    shape_arrOpt();
    shape_generic();
    shape_genField();
    shape_genAny();
    shape_spread();
    shape_destr();
    await shape_promise();
    shape_cond();
    shape_entries();
    inst_any();
    inst_any_anno();
    inst_unknown();
    inst_any_field();
    inst_any_arr();
    inst_orNull();
    inst_orUndef();
    inst_union();
    inst_recUndef();
    inst_recAsRec();
    inst_mapAny();
    inst_arrOpt();
    inst_generic();
    inst_genField();
    inst_genAny();
    inst_spread();
    inst_destr();
    await inst_promise();
    inst_cond();
    inst_entries();
    console.log("done.");
}

all();
