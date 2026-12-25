// -mm=own rejects: the object `viewOf` returns reads its argument (`@borrows("s")`, #2476), and here it would outlive it.
class View {
    constructor(private at: Opaque, public length: int) {}
}

@borrows("s")
function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}

function first(n: number): View {
    const text = "ab" + n;
    return viewOf(text);
}

function main() {
    print(first(1).length);
}
