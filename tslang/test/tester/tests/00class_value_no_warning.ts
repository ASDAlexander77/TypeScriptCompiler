// A class compared as a value, one whose constructor takes a string: the compiler warned that C would call the constructor
// with its own text (#2435)
class Named {
    v = "";
    constructor(public label: string) {}
    get name(): string { return this.v; }
    set name(text: string) { this.v = text; }
}

class Marked extends Named {
    get name(): string { return "<" + this.v + ">"; }
    set name(text: string) { this.v = text + "!"; }
}

class Other extends Named {}

function main() {
    const item: Named = new Marked("a");
    assert(item.constructor === Marked, "its class");
    assert(item.constructor !== Other, "not another");
    item.name = "x";
    assert(item.name == "<x!>", "a setter given a string");
    const made = item.constructor;
    assert(made == Marked, "kept in a variable");
    print("done.");
}
