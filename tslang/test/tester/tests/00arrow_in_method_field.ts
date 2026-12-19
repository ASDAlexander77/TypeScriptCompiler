// An arrow that captures a variable, given to a method's field of an object type (`{ describe(): string }`): called
// through the field with the object first, it read that where its captures are - garbage, or a crash (#1962). It is
// the method it stands for when it reads no `this`, `arguments` or `super`.
class Sq {
    side = 2;
    describe() {
        return "sq" + this.side;
    }
}

function wrap(c: Sq): { describe(): string } {
    return { describe: () => c.describe() };
}

function wrapWithField(c: Sq): { side: number; describe(): string } {
    return { side: 5, describe: () => c.describe() };
}

function counter(): { inc(by: number): number; get(): number } {
    let n = 0;
    return {
        inc: (by: number) => (n += by),
        get: () => {
            return n;
        },
    };
}

function main() {
    assert(wrap(new Sq()).describe() == "sq2", "a capture");
    const w = wrapWithField(new Sq());
    assert(w.describe() == "sq2" && w.side == 5, "beside a field");
    const c = counter();
    c.inc(2);
    c.inc(3);
    assert(c.get() == 5, "a let captured, written and read");
    const o: { f: () => number } = { f: () => 7 };
    assert(o.f() == 7, "a function's field, as before");
    print("done.");
}
