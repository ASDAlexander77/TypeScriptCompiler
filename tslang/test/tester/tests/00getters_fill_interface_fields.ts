// A class or an object literal fills an interface's field by accessors of another type than the field's: a whole number for a
// `number`, one member of a union, a subclass (#3043), and a field that may be missing, `name?: string` (#3025).
class Animal { legs = 4; }
class Dog extends Animal { bark = 1; }

interface Shape { size: number; id: string | number; pet: Animal | null; kind: "a" | "b"; }
class Box {
    private items = 3;
    get size() { return this.items; }
    set size(v) { this.items = v; }
    get id() { return 7; }
    get pet() { return new Dog(); }
    get kind() { return "b" as const; }
}

interface Named { name?: string; n?: number; big?: boolean; }
class Counted {
    k = 3;
    label = "q";
    get name() { return this.label + this.k; }
    get n() { return this.k; }
    set n(v) { this.k = v; }
    get big() { return this.k > 4; }
}
class Plain implements Named { name?: string = "plain"; }
class Maybe {
    held: string | undefined;
    sets = 0;
    get name() { return this.held; }
    set name(v: string | undefined) { this.sets++; this.held = v; }
}
class Throws { get name(): string { throw "no name"; } }

function nameOf(v: Named) {
    const text = "-" + 1;
    try { return (v.name ?? "none") + text; } catch (e) { return "caught" + text; }
}

function main() {
    const box = new Box();
    const shape: Shape = box;
    assert(shape.size + 0.5 == 3.5, "a whole number");
    shape.size = 8;
    assert(shape.size == 8 && box.size == 8, "set");
    assert(shape.id === 7, "one of a union");
    assert(shape.pet!.legs == 4, "a subclass");
    assert(shape.kind == "b", "a literal");

    const counted = new Counted();
    const named: Named = counted;
    assert(named.name === "q3" && named.n === 3 && named.big === false, "optional fields");
    named.n = 9;
    assert(named.n === 9 && counted.k == 9 && named.big === true, "an optional field set");
    assert(named.name?.length == 2, "read by ?.");

    const maybe = new Maybe();
    const seen: Named = maybe;
    assert(seen.name === undefined, "gives undefined");
    seen.name = "z" + 1;
    assert(seen.name === "z1" && maybe.held === "z1", "set through the interface");
    seen.name = undefined;
    assert(seen.name === undefined && maybe.held === undefined && maybe.sets == 2, "set to undefined");

    let k = 2;
    const literal: Named = { get name() { return "lit" + k; }, set name(v) { k++; }, get n() { return k; } };
    assert(literal.name === "lit2" && literal.n === 2 && literal.big === undefined, "an object literal");
    literal.name = "x";
    assert(literal.name === "lit3", "its setter");

    let all = "";
    const list: Named[] = [new Counted(), new Plain(), { name: "obj" }, {}, new Throws()];
    for (const v of list) all += nameOf(v) + " ";
    assert(all == "q3-1 plain-1 obj-1 none-1 caught-1 ", all);

    let sum = 0;
    for (let i = 0; i < 500; i++) { for (const v of list) sum += nameOf(v).length; }
    assert(sum == 500 * 30, "many reads");
}

main();
print("done.");
