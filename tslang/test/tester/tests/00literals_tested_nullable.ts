// A text, a number or a field tested against literals is one of them where that type is wanted, a nullable one too (#3033); a union of
// literals fits a constraint each of them fits (#3032); a list of whole numbers `as const` is one of them (#3026)
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

function maybe(t: string | undefined): string {
    if (t === "(" || t === ")") { const v: "(" | ")" = t; return v; }
    return "no";
}
same("maybe", maybe("(") + maybe("a") + maybe(undefined), "(nono");

function early(t: string | undefined): string {
    if (t !== "(" && t !== ")") return "-";
    const v: "(" | ")" = t;
    return v;
}
same("early", early(")") + early("a") + early(undefined), ")--");

function whole(t: number | undefined): number {
    if (t === 1 || t === 2) { const v: 1 | 2 = t; return v; }
    return 0;
}
same("whole", `${whole(1)}${whole(3)}${whole(undefined)}${whole(2)}`, "1002");

function field(o: { t?: string }): string {
    if (o.t === "x" || o.t === "y") { const v: "x" | "y" = o.t; return v; }
    return "none";
}
same("field", field({ t: "x" }) + field({}) + field({ t: "q" }), "xnonenone");

type Method = "GET" | "POST";
function method(m: Method) { return "h" + m; }
function given(t: string | undefined, d: string | null): string {
    const first = t === "GET" || t === "POST" ? method(t) : "-";
    return first + (d === "GET" ? method(d) : "-");
}
same("given", given("GET", null) + given(undefined, "GET"), "hGET--hGET");

function groupBy<T, K extends string | number>(items: T[], key: (item: T) => K): K { return key(items[0]); }
function only<K extends number>(k: K): K { return k; }
const texts: { q: "a" | "b" }[] = [{ q: "b" }];
const numbers: { q: 1 | 2 }[] = [{ q: 2 }];
same("constraint", groupBy(texts, (s) => s.q) + groupBy(numbers, (s) => s.q), "b2");
const two: 1 | 2 = numbers[0].q;
same("only", `${only(two) + only(5)}`, "7");

const sizes = [1, 2, 4] as const;
type Size = typeof sizes[number];
let sum = 0;
for (const n of sizes) { const z: Size = n; sum += z * 2; }
same("sizes", `${sum} ${sizes.length} ${sizes[2]}`, "14 3 4");
print("done.");
