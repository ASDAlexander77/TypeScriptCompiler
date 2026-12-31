// An object whose field has to be converted for an optional member of an interface: a text for `string | number`. The question
// whether the object could stand for the interface as it is was answered yes, and the member refused after it (#2832)
interface Options { mode?: string | number; n?: int; }

function modeOf(o: Options): string {
    const mode = o.mode;
    return typeof mode == "string" ? `text ${mode}` : mode == undefined ? "none" : `number ${mode}`;
}

function run<T>(value: T, options: Options): T { print(modeOf(options)); return value; }
function first<T>(options: Options, value: T): T { return modeOf(options) == "text f" ? value : value; }

class Runner {
    run<T>(value: T, options?: Options): string { return options ? modeOf(options) : "no options"; }
}

interface Boxed<X> { d?: string | number; x: X; }
function xOf<T>(b: Boxed<T>): T { return b.x; }

interface Nested { inner?: Options; tag?: "a" | "b" | int; }
function nested<T>(v: T, o: Nested): string { return o.inner ? modeOf(o.inner) : "none"; }

function countOf<T>(v: T, os: Options[]): string { let r = ""; for (const o of os) r += modeOf(o) + ","; return r; }

function main() {
    assert(run(1, { mode: "b" }) == 1, "inferred");
    assert(run("s", { mode: 2 }) == "s" && run<number>(2, {}) == 2, "a number, none");
    assert(first({ mode: "f" }, 3) == 3, "the object first");

    const r = new Runner();
    assert(r.run(1, { mode: "m" }) == "text m" && r.run(true) == "no options", "a method");

    const arrow = <T>(value: T, o: Options): string => modeOf(o);
    assert(arrow(1, { mode: 5, n: 1 }) == "number 5", "an arrow");

    assert(xOf({ d: "b", x: 7 }) == 7, "a generic interface");
    assert(nested(1, { inner: { mode: "in" } }) == "text in" && nested(1, {}) == "none", "nested");

    assert(countOf(1, [{ mode: "a" }, { mode: 1, n: 2 }, {}]) == "text a,number 1,none,", "an array of them");

    // not generic, the object made before
    const made = { mode: "x", n: 4 };
    assert(modeOf(made) == "text x" && made.mode == "x", "made before");
    const o: Options = made;
    assert(o.n == 4 && modeOf(o) == "text x", "a variable");
    print("done.");
}
