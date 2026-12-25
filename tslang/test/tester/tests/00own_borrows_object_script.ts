// At the top of a script (#2476): an object that reads a string literal (`@borrows("s")`) may be kept in a
// global - a literal is never given back. As `const m = /\d+/.exec("a1")` of the default library is.
class View {
    constructor(private at: Opaque, public length: int) {}

    get text(): string {
        return <string>this.at + "";
    }
}

class Maker {
    @borrows("s")
    view(s: string): View | null {
        return s.length > 0 ? new View(<Opaque>s, s.length) : null;
    }
}

@borrows("s")
function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}

const top = new Maker().view("top");
assert(top != null && top.text == "top", "method");
const other = viewOf("other");
assert(other.text == "other" && other.length == 5, "function");
print("done.");
