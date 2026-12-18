// Local const arrows calling each other (#1871), String.raw (#1872), a generator's return() and throw() (#1874),
// Number of an array (#1878), a static method's `this:` (#1880),
// optional elements of tuples (#1881, #1882), Parameters<typeof f> (#1883), JSON.parse given to arrays (#1886),
// a static method as a callback (#1887), counts[k]++ of a key union (#1888), Capitalize of a union (#1889),
// <number> of a number | null (#1890), BigInt of "0x" / "0b" / "0o" text (#1900)

type Entry = [name: string, score: number, note?: string];
type Loose = [string, number, string?];

interface P { id: number }
function show(p: P) { return "id" + p.id; }
function one(n: number) { return n * 2; }

class Model {
    static made = 0;
    static create(this: typeof Model, name: string) {
        Model.made++;
        return name + Model.made;
    }
}

class Pt {
    constructor(public x: number) {}
    static from(o: { x: number }) { return new Pt(o.x); }
}

function* nums() { let i = 0; while (true) yield i++; }

type Ev = Capitalize<"click" | "hover">;

function main() {
    // #1871
    const even = (k: number): boolean => k === 0 ? true : odd(k - 1);
    const odd = (k: number): boolean => k === 0 ? false : even(k - 1);
    assert(even(10) && odd(7) && !odd(4), "local arrows calling each other");

    // #1872
    const n = 3;
    assert(String.raw`a\nb${n}` == "a\\nb3" && String.raw`C:\temp`.length == 7, "String.raw");

    // #1874
    const g = nums();
    assert(g.next().value == 0 && g.next().value == 1, "generator next");
    const r = g.return(99);
    assert(r.value == 99 && r.done && g.next().done, "generator return()");
    let thrown = "";
    try {
        nums().throw("boom");
    } catch (e) {
        thrown = <string>e;
    }
    assert(thrown == "boom", "generator throw()");

    // #1878
    const empty: number[] = [];
    assert(Number(empty) == 0 && Number([5]) == 5 && Number(["7"]) == 7 && isNaN(Number([1, 2])), "Number of an array");

    // #1880
    assert(Model.create("m") == "m1", "a static method's this:");

    // #1881, #1882
    const es: Entry[] = [["a", 1], ["b", 2, "late"]];
    let notes = "";
    for (const [name, score, note] of es) notes += name + score + (note ?? "-");
    assert(notes == "a1-b2late", "named tuple with an optional element");
    const e: Loose = ["a", 1];
    const f: Loose = ["b", 2, "x"];
    assert(e.length == 2 && f.length == 3, "length of a tuple without its optional element");

    // #1883
    const args: Parameters<typeof show> = [{ id: 3 }];
    assert(show(...args) == "id3", "Parameters of a function of one interface");
    const single: Parameters<typeof one> = [4];
    assert(one(...single) == 8 && single.length == 1, "Parameters of one parameter");

    // #1886
    const parsed: number[] = JSON.parse("[1, 2.5, 3]");
    assert(parsed.length == 3 && parsed[1] == 2.5, "JSON.parse to number[]");
    const strs: string[] = JSON.parse('["a","b"]');
    assert(strs.join("+") == "a+b", "JSON.parse to string[]");

    // #1887
    const raw = [{ x: 6 }, { x: 1 }];
    assert(raw.map(Pt.from).map((p) => p.x).join(",") == "6,1", "a static method as a callback");

    // #1888
    const counts = { a: 0, b: 0 };
    for (const k of ["a", "b", "b"] as ("a" | "b")[]) counts[k]++;
    const key = "a" as "a" | "b";
    const before = counts[key]++;
    const after = ++counts[key];
    assert(counts.a == 3 && counts.b == 2 && before == 1 && after == 3, "counts[k]++ of a key union");

    // #1889
    const ev: Ev = "Hover";
    assert(ev == "Hover", "Capitalize of a union");

    // #1890
    const maybe: number | null = 5;
    assert(<number>maybe == 5, "<number> of a number | null");

    // #1900
    assert(BigInt("0x1f") == 31n && BigInt("0b101") == 5n && BigInt("0o7") == 7n && BigInt("  12 ") == 12n && BigInt("010") == 10n,
           "BigInt of prefixed text");

    print("done.");
}
