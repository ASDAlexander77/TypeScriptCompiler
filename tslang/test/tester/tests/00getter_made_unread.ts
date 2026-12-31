// A getter whose result nothing reads runs, and what it makes is freed (#2896), through an interface too; `undefined` chosen
// by a condition for a function field (#2897)
let runs = 0;
class Box { constructor(public s: string) {} }
class G {
    b = "q";
    get made(): Box { runs++; return new Box("a" + runs); }
    get list(): string[] { runs++; return [this.b, "x"]; }
    get text(): string { runs++; return this.b + runs; }
}
interface IG { readonly made: Box; readonly text: string; readonly list: string[] }
interface F { s: string; f?: () => number }
function yes(): boolean { return true; }

function main() {
    const g = new G();
    for (let i = 0; i < 100; i++) { g.made; g.list; g.text; }
    assert(runs == 300, "of a class");
    if (typeof g.text === "string") runs++;
    assert(runs == 302, "of a typeof");
    const n: IG = g;
    for (let i = 0; i < 100; i++) { n.made; n.list; n.text; }
    assert(runs == 602, "of an interface");
    const o: F = { s: "a", f: yes() ? undefined : undefined };
    assert(o.f === undefined, "undefined either way");
    print("done.");
}
main();
