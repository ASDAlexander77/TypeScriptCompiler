// A value typed `object` is made text, walked and written as what it holds (#2641), and the keys of an object are those
// JavaScript has: no `#field`, no private field of a class of the default library (#2637)
class P {
    public x = 1;
}

class WithText {
    public x = 1;
    toString(): string {
        return "text of it";
    }
}

class Hidden {
    public a = 1;
    private b = 2;
    #c = 3;
    has(other: Hidden): boolean {
        return #c in other && this.#c == 3;
    }
}

class Limit extends TypeError {
    public limit = 10;
}

class Tagged extends Map<string, number> {
    public tag = 1;
}

function check(what: string, got: string, expected: string) {
    if (got != expected) {
        throw new Error(what + ": got " + got + ", expected " + expected);
    }
}

function textOf(o: object): string {
    return `${o}`;
}

function maybe(there: boolean): object | null {
    return there ? new P() : null;
}

function given(p: P | null): object | null {
    return p;
}

function either(first: boolean): object | null {
    return first ? new P() : new WithText();
}

// what an `object | null` holds is read as an object is, not as the address it was kept at
function nullable() {
    check("its keys", Object.keys(maybe(true)!).join(), "x");
    check("given", Object.keys(given(new P())!).join() + `${given(null) === null}`, "xtrue");
    check("either", `${either(true)} ${either(false)}`, "[object Object] text of it");
    const field: { held: object | null } = { held: new P() };
    const back: object = field.held!;
    const held: any = back;
    check("from a field", `${held.x}`, "1");
    const narrowed = maybe(true);
    if (narrowed !== null) {
        const known: object = narrowed;
        check("narrowed", Object.keys(known).join(), "x");
    }
}

function objects() {
    const o: object = new P();
    console.log(o);
    check("template", `${o}`, "[object Object]");
    check("concatenated", "<" + o + ">", "<[object Object]>");
    check("String()", String(o), "[object Object]");
    check("its toString", textOf(new WithText()), "text of it");
    check("a literal", textOf({ a: 1 }), "[object Object]");
    check("an array", textOf([1, 2]), "1,2");
    check("null", `${maybe(false)}`, "null");
    check("not null", `${maybe(true)}`, "[object Object]");
    const literal: object = { a: 1, b: "x" };
    console.log(literal, [literal], { held: literal });
    let keys = "";
    for (const k in literal) {
        keys += k + ";";
    }

    check("for...in", keys, "a;b;");
}

function keysOf() {
    const hidden = new Hidden();
    check("in", `${hidden.has(hidden)}`, "true");
    check("Object.keys", Object.keys(hidden).join(), "a,b");
    check("JSON", JSON.stringify(hidden), '{"a":1,"b":2}');
    check("an Error", JSON.stringify(new Error("x")), '{"message":"x","name":"Error"}');
    const held: any = new Error("x");
    check("an Error in an any", JSON.stringify(held), JSON.stringify(new Error("x")));
    check("in an object", JSON.stringify({ e: new Error("x") }), '{"e":{"message":"x","name":"Error"}}');
    check("a subclass", JSON.stringify(new Limit("y")), '{"message":"y","name":"TypeError","limit":10}');
    check("a copy", JSON.stringify({ ...hidden }), '{"a":1,"b":2}');
    check("a copy of an Error", JSON.stringify({ ...new Error("x") }), '{"message":"x","name":"Error"}');
    check("of a Map", Object.keys(new Tagged()).join(), "tag");
}

function main() {
    objects();
    nullable();
    keysOf();
    console.log("done.");
}
