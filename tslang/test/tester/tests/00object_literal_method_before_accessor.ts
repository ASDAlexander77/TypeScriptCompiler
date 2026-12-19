// A method of an object literal reads and writes, through `this`, an accessor written after it: `this` had only the
// members made before it ("Can't resolve property 'f'", #1931)
function main() {
    const w = {
        c: 100,
        show() {
            return this.f;
        },
        get f() {
            return this.c * 2;
        },
    };
    assert(w.show() == 200, "get after");

    const v = {
        c: 1,
        bump() {
            this.f = 5;
            return this.f;
        },
        get f() {
            return this.c;
        },
        set f(x: number) {
            this.c = x * 10;
        },
    };
    assert(v.bump() == 50 && v.c == 50, "get and set after");

    const u = {
        n: 3,
        twice() {
            return this.dbl * 2;
        },
        get dbl() {
            return this.n * 2;
        },
        label: "x",
    };
    assert(u.twice() == 12 && u.label == "x" && u.dbl == 6, "a field after");

    print("done.");
}
