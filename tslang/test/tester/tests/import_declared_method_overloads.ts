// TSLANG 233 (user ruling, option 1): a declared class's method of several signatures is the one function its class
// exports, of the union of their types at each parameter (optional where one has none) and of their results:
// `show(x: number | string, digits?: number): string` here. Only the first was used (`show("q")` was refused).
declare class Fmt {
    tag: string;
    constructor(tag: string);
    show(x: number, digits: number): string;
    show(x: string): string;
}

function main() {
    const f = new Fmt("t");
    assert(f.show(5, 2) == "t:n2=5", "the first signature");
    assert(f.show("q") == "t:s=q", "the second signature");
    print("done.");
}
