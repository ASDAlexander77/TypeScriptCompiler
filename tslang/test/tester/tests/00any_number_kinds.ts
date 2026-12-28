// A number of every kind, boxed as an `any`: as a key, and as a value written through an `any`. An array's length says
// "index" and a string's "i32", which were no numbers there: a read gave undefined and a write threw (#2619)

class P {
    n: number = 0;
    i: int = 0;
    o?: number;
    f: f32 = 0;
}

function keys(name: string, k: any) {
    const a: any = ["x", "y", "z"];
    const t: any = [1, "q", "w"];
    const s: any = "abc";
    const o: any = { "2": "two", b: 1 };
    assert(a[k] == "z", name + ": an array");
    assert(t[k] == "w", name + ": a tuple");
    assert(s[k] == "c", name + ": a string");
    assert(o[k] == "two", name + ": an object");
    assert(k in a, name + ": in");
}

function writes(name: string, k: any) {
    const p = new P();
    const held: any = p;
    held.n = k;
    held.i = k;
    held.o = k;
    held.f = k;
    assert(p.n == 2 && p.i == 2 && p.o == 2 && p.f == 2, name + ": a field");

    const l: any = { v: 1 };
    l.v = k;
    assert(l.v == 2, name + ": an object's");

    const numbers = [0, 0, 0];
    const q: any = numbers;
    q[0] = k;
    q[k] = 7;
    assert(numbers[0] == 2 && numbers[2] == 7, name + ": an element");
}

function all(name: string, k: any) {
    keys(name, k);
    writes(name, k);
}

// what is no number is still refused
function threw(f: () => void): boolean {
    try {
        f();
    } catch (e) {
        return true;
    }

    return false;
}

function main() {
    const one = 1.5;
    all("length", [1, 2].length);
    all("string length", "xy".length);
    all("i8", <i8>2);
    all("s8", <s8>2);
    all("u8", <u8>2);
    all("i16", <i16>2);
    all("s16", <s16>2);
    all("u16", <u16>2);
    all("i32", <i32>2);
    all("s32", <s32>2);
    all("u32", <u32>2);
    all("i64", <i64>2);
    all("s64", <s64>2);
    all("u64", <u64>2);
    all("f32", <f32>2);
    all("f64", <f64>2);
    all("number", one + 0.5);

    const p: any = new P();
    const q: any = [0, 0];
    assert(threw(() => { p.n = "2"; }), "a string is not a number's");
    assert(threw(() => { p.f = "2"; }), "a string is not an f32's");
    assert(threw(() => { q[0] = true; }), "a boolean is not an element's");
    const text: any = ["a"];
    const n: any = [1].length;
    assert(threw(() => { text[0] = n; }), "a length is not a string's");
    print("done.");
}
