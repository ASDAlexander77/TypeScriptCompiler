// `@borrows("s")` on a function that returns an object of its own (#2476): the object reads the argument where
// the argument is, by an address it does not own. Under -mm=own the caller owns the object, which may not
// outlive the argument; the other memory models ignore the decorator.
class View {
    constructor(private at: Opaque, public length: int) {}

    get text(): string {
        return <string>this.at + "";
    }
}

class Maker {
    @borrows("s")
    view(s: string): View {
        return new View(<Opaque>s, s.length);
    }

    // a result of its own on one path, what a call that borrows gives on the other
    @borrows("s")
    maybe(s: string, wanted: boolean): View | null {
        if (!wanted) {
            return null;
        }

        return this.view(s);
    }
}

@borrows("s")
function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}

// a number read out of the object is a copy: it leaves the function
function lengthOf(n: number): int {
    const text = "ab" + n;
    const v = viewOf(text);
    return v.length;
}

function total(count: int): int {
    let sum = 0;
    for (let i = 0; i < count; i++) {
        const text = "word" + i;
        const v = viewOf(text);
        sum += v.length + v.text.length;
    }

    return sum;
}

// a string literal is never given back: a view of one may be kept anywhere
const top = viewOf("top");

function main() {
    assert(top.text == "top", "top");
    const m = new Maker();
    const text = "abc" + 12;
    const v = m.view(text);
    assert(v.text == "abc12", "view");
    assert(v.length == 5, "length");

    const w = m.maybe(text, true);
    assert(w != null && w.text == "abc12", "maybe");
    assert(m.maybe(text, false) == null, "none");

    assert(lengthOf(345) == 5, "lengthOf");
    assert(viewOf("literal").text == "literal", "literal");
    assert(total(10) == 100, "total");
    print("done.");
}
