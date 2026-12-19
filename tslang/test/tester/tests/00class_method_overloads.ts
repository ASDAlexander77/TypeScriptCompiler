// Method overloads, as constructor overloads: a class implements one method name more than once, and a call picks the
// one its arguments fit best, at compile time. A derived class overrides an overload by giving its parameters; one with
// other parameters is an overload of its own.
class Text {
    constructor(public value: string) {}

    add(n: number): string {
        return this.value + "#" + n;
    }

    add(s: string): string {
        return this.value + "+" + s;
    }

    add(a: number, b: number): string {
        return this.value + "#" + (a + b);
    }

    static of(n: number): Text {
        return new Text("n" + n);
    }

    static of(s: string): Text {
        return new Text(s);
    }

    describe(): string {
        // from inside the class, through `this`
        return this.add(1) + " " + this.add("x");
    }
}

class Loud extends Text {
    // overrides `add(s: string)`
    add(s: string): string {
        return this.value + "++" + s;
    }

    // an overload of its own
    add(flag: boolean): string {
        return this.value + (flag ? "!" : "?");
    }
}

function main() {
    const t = new Text("t");
    assert(t.add(2) == "t#2", "by a number");
    assert(t.add("s") == "t+s", "by a string");
    assert(t.add(2, 3) == "t#5", "by two numbers");
    assert(t.describe() == "t#1 t+x", "through this");

    assert(Text.of(4).value == "n4" && Text.of("w").value == "w", "static overloads");

    const l = new Loud("l");
    assert(l.add(2) == "l#2", "the base's overload");
    assert(l.add("s") == "l++s", "the override");
    assert(l.add(true) == "l!", "the derived class's own overload");

    // through the base class: the override is called
    const b: Text = l;
    assert(b.add("q") == "l++q", "virtual through the base");
    assert(b.add(7) == "l#7", "the base's own through the base");

    print("done.");
}
