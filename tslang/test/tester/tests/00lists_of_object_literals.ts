// A list of object literals is of one shape, whose fields some of them lack are optional (#3114, #3115); a list of objects is given for
// a list of ones with fewer fields, or others: another list of the same objects (#3113)
type Named = { name: string };
type Emp = { name: string; pay: number; tags: string[] };

function first(list: { k: string }[]) { list[0].k = "z"; return list[0].k; }
function pays(list: { pay: number }[]) { let total = 0; for (const x of list) total += x.pay; return total; }
function sorted<T extends Named>(list: T[]) { return list.length > 0 ? list[list.length - 1].name : ""; }
function made(i: number): Named[] { const list = [{ name: "q" + i, w: 2.5 }]; return list; }

function missingFields() {
    const xs = [{ a: 1, b: "x" }, { a: 2, c: 3.5 }, { a: 3.5 }];
    assert(xs[0].c === undefined && xs[1].b === undefined && xs[1].c === 3.5 && xs[2].b === undefined, "missing fields");
    let keys = "";
    for (const x of xs) keys += ("b" in x ? "b" : "-") + ("c" in x ? "c" : "-");
    assert(keys == "b--c--", "in");
    xs[1].b = "y";
    xs.push({ a: 4, b: "w" });
    assert(xs[1].b === "y" && xs[3].b === "w" && xs[3].c === undefined, "written after");

    const ys = [{ a: 1, f: () => 5 }, { a: 2, g: (x: number) => x * 2 }, { a: 3, on: true }];
    assert(ys[0].f!() == 5 && !ys[1].f && ys[1].g!(4) == 8 && ys[0].on === undefined && ys[2].on === true, "functions and booleans");

    const ms = [{ a: 1, m(k: number) { return k + this.a; } }, { a: 2, n(k: string) { return k + this.a; } }];
    ms[0].a = 10;
    assert(ms[0].m!(1) == 11 && !ms[0].n && ms[1].n!("s") == "s2" && !ms[1].m, "methods");

    const ps = [{ p: { a: 1 }, t: "x" }, { p: { b: 2 }, u: [1, 2] }];
    assert(ps[0].p.a === 1 && ps[1].p.a === undefined && ps[1].u!.length == 2 && !ps[0].u, "nested");

    const os = [{ a: 1, b: 2 }, { b: 3, a: 4 }];
    assert(os[1].a == 4 && os[1].b == 3, "another order");

    let area = 0;
    for (const s of [{ kind: "circle" as const, r: 1 }, { kind: "square" as const, s: 2.5 }]) {
        if (s.kind === "circle") area += s.r; else area += s.s;
    }
    assert(area == 3.5, "told apart by a literal");
}

function fewerFields(i: number) {
    const xs = [{ k: "a" + i, go: 1 }, { k: "b", go: 2 }];
    assert(first(xs) == "z" && xs[0].k == "z" && xs[0].go == 1, "the same objects");
    const es: Emp[] = [{ name: "b" + i, pay: 2, tags: ["x" + i] }, { name: "a", pay: 1.5, tags: [] }];
    assert(pays(es) == 3.5 && sorted(es) == "a", "other fields, a constraint");
    const ns: Named[] = es;
    ns[0].name = "zz" + i;
    ns.push({ name: "only" });
    assert(es[0].name == "zz" + i && es.length == 2 && ns.length == 3 && es[0].tags[0] == "x" + i, "a variable");
    const held: { list: Named[] } = { list: es };
    assert(held.list.length == 2 && made(i)[0].name == "q" + i, "a field, a result");
    const some: ({ k: string; go: number } | null)[] = [{ k: "a", go: 1 }, null];
    const fewer: ({ k: string } | null)[] = some;
    assert(fewer[0]!.k == "a" && fewer[1] === null, "null among them");
}

// an object out of such a list said to be one of the shapes: the one its tag names
type Shape = { kind: "circle"; r: number } | { kind: "sq"; s: number; name?: string } | { kind: "none" };

function area(s: Shape) {
    switch (s.kind) {
        case "circle": return 3 * s.r;
        case "sq": return s.s * s.s + (s.name ? s.name.length : 0);
        case "none": return 0;
    }
}

function saidToBe(i: number) {
    const list = [{ kind: "circle", r: 2 }, { kind: "sq", s: 3.5, name: "q" + i }, { kind: "none" }, { kind: "sq", s: 1 }];
    let sum = 0;
    for (const x of list) sum += area(x as Shape);
    assert(sum == 6 + 12.25 + ("q" + i).length + 1, "said to be a shape");
    for (const s of list as Shape[]) sum -= area(s);
    assert(sum == 0, "a list said to be one of shapes");
}

missingFields();
for (let i = 0; i < 100; i++) saidToBe(i);
for (let i = 0; i < 100; i++) fewerFields(i);
print("done.");
