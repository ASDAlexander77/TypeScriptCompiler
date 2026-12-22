// console.table as Node prints it: chosen columns, objects, records, Map, Set, class instances, missing fields (#2218)
interface R { n: string; v?: number }
class B { constructor(public id: number) { } }
class P extends B { constructor(id: number, public q: number, public t: number[]) { super(id); } get z() { return 1; } m() { } }
function fields() {
    const rs: R[] = [{ n: "a", v: 1 }, { n: "bc" }];
    console.table(rs);
    console.table([new P(5, 1, [1, 2])]);
    console.table([]);
    const none: number[] = [];
    console.table(none);
    console.table([{ a: { c: 1 }, d: [1, { e: 1 }] }]);
    console.table([1, null, undefined]);
}

function values() {
    console.table([{ a: 1, b: "x" }, { a: 2, b: "y" }]);
    console.table([{ a: 1, b: "x" }], ["b"]);
    console.table([{ a: 1, b: "x" }], ["b", "zz"]);
    console.table({ x: { a: 1 }, y: { a: 2 } });
    const m: Record<string, number> = { a: 1, b: 2 };
    console.table(m);
    const n: Record<string, { q: number; s: string }> = { one: { q: 1, s: "é" }, two: { q: 2, s: "日本" } };
    console.table(n);
    console.table(new Map([["k", 1], ["l", 2]]));
    console.table(new Set(["p", "q"]));
    console.table([1, "a"]);
    console.table([{ a: 1 }, { b: "x" }]);
    console.table([true, false]);
    console.table([[1, 2], [3]]);
    console.table([1.5, 2]);
    console.table("text");
    console.table({ host: "h", port: 80 });
}

function main() {
    values();
    fields();
    console.log("done.");
}
