// a union of a text and a number, a boolean or null: printed, joined, widened, kept, and a parameter of one that is read
// and then given away (-mm=own refused each, #2842, #2843)
function lit(v: number) { return v === 1 ? "s" : v + 1; }
function litNested(v: number) { return v === 1 ? "s" : v === 2 ? "tt" : v; }
function litBool(v: number) { return v === 1 ? "s" : v > 5; }
function litOrFalse(b: boolean) { return b ? "yes" : false; }
function litThree(v: number) { return v > 1 ? "a" : v > 0 ? 1 : true; }
function litNull(v: number) { return v === 1 ? "s" : null; }

function made(v: number): string | number { return v === 1 ? "s" + v : v; }
function madeBool(v: number): string | boolean { return v === 1 ? "s" + v : v > 5; }
function madeAny(v: number): string | boolean | null { return v === 1 ? "s" + v : v > 5 ? true : null; }

function showAndReturn(x: string | number) { print(x); return x; }
function textAndReturn(x: string | number) { const t = `${x}!`; print(t); return x; }
function copyAndReturn(x: string | number) { const y = x; print(y); return y; }
function choose(x: string) {
    const t = x.length > 1 ? x : x + 1;
    print(t);
    return x;
}
function chooseBoth(x: string) {
    const t = x.length > 1 ? x : x + 1;
    if (t.length > 5) return t;
    return x;
}

function chooseAndKeep(list: string[], x: string) {
    const k = x.length > 3 ? x : "p" + x;
    list.push(x);
    return k;
}

class Holder {
    f: string | number = 0;
    set(x: string | number) { print(x); this.f = x; }
}

function widened() {
    const r = lit(1);
    const k: string | number | null = r;
    print(r, k);
    assert(k === "s");
    const n: string | number = lit(2);
    assert(n === 3);
    const q: string | null = litNull(1);
    assert(q === "s" && litNull(2) === null);
    const list: (string | number)[] = [];
    for (let i = 0; i < 3; i++) list.push(lit(i));
    assert(list[0] === 1 && list[1] === "s" && list[2] === 3);
    const o: { f: string | number } = { f: 0 };
    o.f = lit(1);
    assert(o.f === "s");
    o.f = lit(2);
    assert(o.f === 3);
}

function readBack() {
    print(lit(1), lit(2), litNested(2), litBool(1), litBool(9));
    const r = madeBool(1);
    print(r);
    print(r);
    assert(`${r}` + "!" === "s1!");
    let a = madeAny(1);
    print(a);
    a = madeAny(2);
    print(a);
    a = madeAny(9);
    assert(a === true);
    let s = "";
    for (let i = 0; i < 4; i++) s += lit(i);
    assert(s === "1s34");
    const t = litNested(2);
    const u: string = typeof t == "string" ? t : "n";
    assert(u === "tt");
}

function tested() {
    const v = litOrFalse(true);
    if (v) assert(v.length === 3);
    print(v, litOrFalse(false));
    assert((litOrFalse(false) || "no") === "no");
    assert((litOrFalse(true) || "no") === "yes");
    print(litThree(0), litThree(1), litThree(2));
    assert(`${litThree(0)} ${litThree(1)} ${litThree(2)}` === "true 1 a");
}

function given(n: number) {
    const list: string[] = [];
    assert(chooseAndKeep(list, "a" + n) === "pa" + n);
    assert(chooseAndKeep(list, "abcd" + n) === "abcd" + n);
    assert(list.length === 2 && list[0] === "a" + n && list[1] === "abcd" + n);
    assert(showAndReturn(made(n)) === made(n));
    assert(textAndReturn(made(n)) === made(n));
    assert(copyAndReturn(made(n)) === made(n));
    assert(choose("a" + n) === "a" + n);
    assert(chooseBoth("a" + n) === "a" + n);
    const h = new Holder();
    h.set(made(n));
    h.set(made(n + 1));
    assert(h.f === made(n + 1));
    h.set(made(1));
    assert(h.f === "s1");
}

function main() {
    widened();
    readBack();
    tested();
    given(1);
    given(7);
    print("done.");
}
