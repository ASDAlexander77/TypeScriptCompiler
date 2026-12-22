// JSON.parse given as a type alias that holds itself (#2108)
type Json = string | number | boolean | null | Json[] | { [k: string]: Json };
type Tree = number | Tree[];

function show(j: Json): string {
    if (j === null) return "null";
    if (Array.isArray(j)) return "[" + j.map(x => show(x)).join(",") + "]";
    if (typeof j === "object") return "{" + Object.keys(j).map(k => k + ":" + show(j[k])).join(",") + "}";
    return typeof j === "string" ? `'${j}'` : String(j);
}

function sum(t: Tree): number {
    if (typeof t === "number") return t;
    let s = 0;
    for (const x of t) s += sum(x);
    return s;
}

function main() {
    const text = show(JSON.parse('{"z":[1,{"y":2.5}],"n":null,"b":[true,"s",[]]}') as Json);
    assert(text == "{z:[1,{y:2.5}],n:null,b:[true,'s',[]]}", "a parsed value as Json");
    const a: any = [1, "x", [2, 3], { q: 1 }];
    assert(show(a as Json) == "[1,'x',[2,3],{q:1}]", "a literal in an any as Json");
    assert(sum(JSON.parse("[1,[2,3],[[4]]]") as Tree) == 10, "a tree of arrays alone");
    print("done.");
}

main();
