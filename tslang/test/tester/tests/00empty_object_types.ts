// `{}` as a type: of a value it takes anything but null and undefined (#3107); as a constraint or a default, in `T & {}` and
// after `extends` it declares no value
type Present<T> = T & {};
type Kind<T> = T extends {} ? "value" : "none";
type MayBeMissing<V> = [V] extends [Present<V>] ? "never" : "maybe";

function kept<T extends {}>(x: T): T { return x; }

function fieldsOf<T, S = {}>(given: T, other: S = {} as S): number {
    let n = 0;
    for (const k in given) n++;
    for (const k in other) n += 10;
    return n;
}

class Box<T = {}> { v: T; constructor(v: T) { this.v = v; } }

function kindOf(x: {}): string { return typeof x; }

function main()
{
    const a: MayBeMissing<string> = "never";
    const b: MayBeMissing<string | undefined> = "maybe";
    assert(a == "never" && b == "maybe", "what may be undefined");
    const c: Kind<string> = "value";
    const d: Kind<undefined> = "none";
    const e: Kind<null> = "none";
    assert(c == "value" && d == "none" && e == "none", "extends {}");

    const s: Present<string | undefined> = "text";
    const n: Present<number | null> = 4.5;
    assert(s.length == 4 && n == 4.5, "T & {}");

    assert(kept("ab").length == 2 && kept(2.5) == 2.5 && kept({ x: 3 }).x == 3, "a constraint");
    assert(fieldsOf({ port: 1 }) == 1, "a default");
    assert(fieldsOf({ port: 1, host: "h" }, { p: "port" }) == 12, "a default not used");
    assert(new Box("s").v == "s" && new Box<number>(1.5).v == 1.5, "a default of a class");

    assert(kindOf("t") == "string" && kindOf(1.5) == "number" && kindOf(true) == "boolean", "a value");

    print("done.");
}

main();
