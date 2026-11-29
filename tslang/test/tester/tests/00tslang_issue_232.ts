// TSLANG 232: a field of an object literal given to a literal-typed field takes only those literals, as a `let` of
// that type does: a `string` (`{ type: s }` for `type: "bar"`), or another literal, is refused (TS2322); it was
// stored. These, that it allows, still compile:

interface Item { type: "bar"; }
type Pair = { kind: "a" | "b"; name: string };

function kindOf(p: Pair): string {
    return p.kind;
}

function main() {
    const k = "a";
    const item: Item = { type: "bar" };
    const pair: Pair = { kind: k, name: "n" };
    const type = "bar" as const;
    const short: Item = { type };
    let w: "a" | "b" = "b";
    assert(item.type == "bar" && pair.kind == "a" && short.type == "bar");
    assert(kindOf({ kind: w, name: "x" }) == "b");
    print("done.");
}
