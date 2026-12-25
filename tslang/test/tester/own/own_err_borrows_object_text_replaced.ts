// -mm=own rejects: the object `viewOf` returns reads its argument (`@borrows("s")`, #2476), and here it would outlive it.
class View {
    constructor(private at: Opaque, public length: int) {}
    get text(): string { return <string>this.at + ""; }
}

@borrows("s")
function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}

function main() {
    let text = "ab" + 1;
    const v = viewOf(text);
    text = "cd" + 2;
    print(v.text, text);
}
