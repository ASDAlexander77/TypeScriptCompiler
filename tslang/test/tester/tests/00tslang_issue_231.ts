// TSLANG 231: null narrowing gaps found by the tsc compiler-tests sweep (strict null checks, tslang's default).
// - `null!` (and `undefined!`) is `never`, as TypeScript types it: given as any type (`null! as P`, `<P>null!`,
//   `let v = null!; v as C`). It was "can't cast from 'null' to 'P' in 'strict null mode'".
// - `const { bar } = o` in `if (o.bar)` is narrowed as `o.bar` is, nested patterns too (`{ nested: { b } }`).
// - An assertion function narrows what follows its call: `check(p !== undefined)` (`asserts value`), `assertIsString(v)`
//   (`asserts v is string`), and in a comma expression, `c ? (check(p !== undefined), p) : null`.
// - `switch ((v.type))` narrows `v` in its cases as `switch (v.type)` does.
// - An object literal given to an interface that narrows a field it inherits (`type: "bar"` of `"foo" | "bar"`), and
//   that interface given as its base: it was "field 'type' not matching type".
// - A class field declared with a literal type and a value (`type: "bar" = "bar"`) keeps it: it implements `type:
//   "bar"` (and `"foo" | "bar"`), it was widened to a string.

class C {
    x = 1;
}

type P = { name: string };

let v = null!;

function check(value: any): asserts value {
    if (!value) {
        throw "assertion failed";
    }
}

function assertIsString(value: unknown): asserts value is string {
    if (typeof value !== "string") {
        throw "not a string";
    }
}

type Foo = { bar: number | null; baz: string; nested: { a: number; b: string | null } };

function destructured(o: Foo): number {
    if (o.bar && o.nested.b) {
        const { bar, baz, nested: { a, b: text } } = o;
        const n: number = bar;
        const s: string = text;
        return n + a + s.length + baz.length;
    }

    return -1;
}

function asserted(p: number | null | undefined): number {
    check(p !== undefined && p !== null);
    const n: number = p;
    return n + 1;
}

function assertedString(value: unknown): number {
    assertIsString(value);
    return value.length;
}

function inComma(p: number | null | undefined, c: boolean): number | null {
    return c ? (check(p !== undefined), p) : null;
}

type FooItem = { type: "foo"; foo: string };
type BarItem = { type: "bar"; bar: number };

interface BaseItem { type: "foo" | "bar" | "baz"; id: number; }
interface BarIface extends BaseItem { type: "bar"; bar: number; }
interface PairIface extends BaseItem { type: "foo" | "baz"; }
interface Kind { kind: 1 | 2; }
interface KindOne extends Kind { kind: 1; }
interface MidItem extends BaseItem { }
interface BarOfMid extends MidItem { type: "bar"; }

class BarClass implements BarIface {
    type: "bar" = "bar";
    bar: number = 2;
    id: number = 4;
}

function barOf(x: BarIface): number {
    return x.bar + x.id;
}

function typeOf(x: BaseItem): string {
    return x.type;
}

function parenthesizedSwitch(item: FooItem | BarItem): number {
    switch ((item.type)) {
        case "bar":
            return item.bar;
        case "foo":
            return item.foo.length;
    }

    return -1;
}

function main() {
    const c = v as C;
    assert(c === null);
    const p = <C>null!;
    assert(p === null);
    const n: number = undefined!;
    assert(n == 0);

    assert(destructured({ bar: 3, baz: "bz", nested: { a: 1, b: "xyz" } }) == 9);
    assert(destructured({ bar: null, baz: "bz", nested: { a: 1, b: "xyz" } }) == -1);
    assert(asserted(4) == 5);
    assert(assertedString("abcd") == 4);
    assert(inComma(7, true) == 7 && inComma(7, false) == null);

    let threw = false;
    try {
        asserted(null);
    } catch (e) {
        threw = true;
    }

    assert(threw, "an assertion that fails throws");

    const bar: BarItem = { type: "bar", bar: 12 };
    assert(parenthesizedSwitch(bar) == 12);

    assert(barOf({ type: "bar", bar: 12, id: 1 }) == 13);
    const barItem: BarIface = { type: "bar", bar: 1, id: 3 };
    assert(typeOf(barItem) == "bar" && barItem.type == "bar");
    const pair: PairIface = { type: "baz", id: 2 };
    assert(typeOf(pair) == "baz");
    const one: KindOne = { kind: 1 };
    const kind: Kind = one;
    assert(kind.kind == 1 && one.kind == 1);
    const barClass = new BarClass();
    const barOfClass: BarIface = barClass;
    const baseOfClass: BaseItem = barClass;
    assert(barOf(barOfClass) == 6 && typeOf(baseOfClass) == "bar");
    const barOfMid: BarOfMid = { type: "bar", id: 5 };
    const mid: MidItem = barOfMid;
    assert(typeOf(mid) == "bar" && mid.id == 5);

    print("done.");
}
