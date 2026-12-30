// Classes held as values of a constructor type in a dictionary, a Record and a Map (#2820)

abstract class Shape { abstract area(): number; }
class Square extends Shape { constructor(private side: number) { super(); } area() { return this.side ** 2; } }
class Strip extends Shape { constructor(private len: number) { super(); } area() { return this.len * 3; } }

type Make = new (n: number) => Shape;

const kinds: { [k: string]: Make } = { square: Square, strip: Strip };
for (const k in kinds) console.log(k, new kinds[k](2).area());

const record: Record<string, Make> = { square: Square };
record["strip"] = Strip;
console.log(new record["strip"](5).area(), Object.keys(record).join(), "strip" in record);

const map = new Map<string, Make>([["square", Square], ["strip", Strip]]);
console.log(new (map.get("strip")!)(2).area(), map.size);
map.delete("strip");
console.log(map.size, map.get("strip") === undefined);

function make(kind: string, n: number) {
    const c = kinds[kind];
    return c ? new c(n) : null;
}
console.log(make("square", 4)!.area(), make("none", 1));

try {
    console.log(new kinds["none"](1).area());
} catch (e) {
    console.log("no such class");
}
console.log("done.");
