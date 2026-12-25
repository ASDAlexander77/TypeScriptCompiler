// -mm=own rejects: the object `viewOf` returns reads its argument (`@borrows("s")`, #2476), and here it would outlive it.
class View {
    constructor(private at: Opaque, public length: int) {}
}

@borrows("s")
function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}

class Holder {
    kept: View | null = null;
}

function fill(h: Holder, n: number) {
    const text = "ab" + n;
    h.kept = viewOf(text);
}

function main() {
    const h = new Holder();
    fill(h, 1);
    print(h.kept!.length);
}
