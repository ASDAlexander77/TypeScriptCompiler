// #1522: `any` given where the type is a union of classes: `instanceof` tells which one it holds
// #1523: a literal type and its own type are the literal (`keyof T & string`)
// #1524: `o[k]` of a `K extends keyof T & string`
class Left { tag = "left"; }

class Right { tag = "right"; value = 5; }

class Lower extends Left { more = "lower"; }

class Other { tag = "other"; }

class Box<A> {
    tag = "box";
    constructor(public v: A) { }
}

function either(a: any): Left | Right { return a; }

function asserted(a: any): Left | Right { return a as any; }

function three(a: any): Left | Right | Other { return a; }

function orNull(a: any): Left | Right | null { return a; }

function boxes(a: any): Box<number> | Right { return a; }

type Keys = keyof { a: number, b: number } & string;

type Reversed = string & ("x" | "y");

type Numbers = (1 | 2) & number;

type OnlyString = ("a" | 1) & string;

type Mapped<T> = { [k in keyof T & string]: string };

function literal(a: "x" & string): string { return a; }

function get<T, K extends keyof T & string>(o: T, k: K): T[K] { return o[k]; }

function getReversed<T, K extends string & keyof T>(o: T, k: K): T[K] { return o[k]; }

function getExtract<T, K extends Extract<keyof T, string>>(o: T, k: K): T[K] { return o[k]; }

function put<T, K extends keyof T & string>(o: T, k: K, v: T[K]) { o[k] = v; }

function main() {
    const r = either(new Right());
    assert(r.tag == "right" && r instanceof Right && !(r instanceof Left), "the second class");
    const l = either(new Left());
    assert(l.tag == "left" && l instanceof Left, "the first class");
    const d = either(new Lower());
    assert(d.tag == "left" && d instanceof Lower, "a class derived from one");
    assert(asserted(new Right()).tag == "right", "as any");
    assert(three(new Other()).tag == "other" && three(new Right()).tag == "right" && three(new Left()).tag == "left", "three classes");
    assert(orNull(null) === null && orNull(new Left())!.tag == "left" && orNull(new Right())!.tag == "right", "or null");
    assert(boxes(new Box<number>(2.5)).tag == "box" && boxes(new Right()).tag == "right", "a generic class");

    let thrown = false;
    try {
        either(new Other());
    } catch (e) {
        thrown = true;
    }
    assert(thrown, "a class of neither");

    const k: Keys = "a";
    const x: Reversed = "y";
    const n: Numbers = 2;
    const s: OnlyString = "a";
    assert(k == "a" && x == "y" && n / 4 == 0.5 && s == "a" && literal("x") == "x", "literals");
    const m: Mapped<{ a: number, b: number }> = { a: "1", b: "2" };
    assert(m.a == "1" && m.b == "2", "a mapped type's keys");

    const o = { a: 2.5, b: "q" };
    assert(get(o, "a") == 2.5 && get(o, "b") == "q", "keyof T & string");
    assert(getReversed(o, "a") == 2.5 && getExtract(o, "b") == "q", "string & keyof T, Extract");
    put(o, "a", 7.5);
    assert(o.a == 7.5, "an element set");

    print("done.");
}
