// #2841: an `any` narrowed to a class, then to a class derived from it: under -mm=own "a value takes a second reference"

class A { n: int = 1; s: string = "a" + "b"; }
class B extends A { m: int = 2; }
class C extends B { }

function both(d: any) { return d instanceof A && d instanceof B; }

function text(i: int) {
    const d: any = new B();
    if (d instanceof A && d instanceof B) d.s = "t" + i;
    return d instanceof A && d instanceof B ? d.s : "none";
}

function made() {
    const d: any = new B();
    const a: any = new A();
    assert(d instanceof A && d instanceof B && !(a instanceof B), "tests in a row");
    assert(both(d) && !both(a) && !both(1), "a parameter");

    if (d instanceof A && d instanceof B) {
        assert(d.m == 2 && d.n == 1 && d.s == "ab", "read");
        const k = new B();
        k.s = d.s;
        assert(k.s == "ab", "a field given on");
    }

    if (d instanceof A) {
        assert(d.n == 1, "the first");
        if (d instanceof B) {
            assert(d.m == 2, "the second");
            assert(!(d instanceof C), "not the third");
        }
    }

    const c: any = new C();
    if (c instanceof A && c instanceof B && c instanceof C) assert(c.s == "ab", "three times");

    let times = 0;
    while (c instanceof A && c instanceof B) {
        times += c.m;
        if (times > 5) break;
    }

    assert(times == 6, "in a loop");
}

function main() {
    for (let i = 0; i < 100; i++) {
        made();
        assert(text(i) == "t" + i, "returned text");
    }

    print("done.");
}
