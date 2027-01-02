// An override whose parameter is of a wider type than the method's it overrides, called through the base: what the call passes is
// converted to what the override takes (#3095)
interface Sized { n: number; }
class Item { n = 2; k = 3; constructor(public name: string) {} }
class Base {
    half(x: number): number { return x / 2; }
    text(x: string): string { return "base " + x; }
    size(x: Item): number { return x.n; }
    count(...xs: number[]): number { return xs.length; }
    len(xs: number[]): number { return xs.length; }
    same(o: Base): boolean { return false; }
    static make(x: number): number | string { return x; }
}
class Part extends Base {
    last: any = null;
    id = 1;
    half(x = 4): number { return x / 4; }
    text(x: string | undefined): string { return "part " + (x ?? "none"); }
    size(x: Sized): number { return x.n * 10; }
    count(...xs: (number | string)[]): number { return xs.length * 2; }
    len(xs: (number | string)[]): number { return xs.length * 3; }
    same(o: Part): boolean { return o.id === this.id; }
    static make(x: number): string { return "p" + x; }
}
class Third extends Part {
    half(x: number | string = 1): number { return typeof x == "number" ? x : 0; }
    text(x: string | number | undefined): string { return "third " + typeof x; }
}
abstract class Of<T> { abstract show(x: T): string; }
class OfNumber extends Of<number> { show(x: number | null): string { return "n" + x; } }
class OfText extends Of<string> { show(x: any): string { return "t" + x; } }

function main() {
    let out = "";
    const bases: Base[] = [new Base(), new Part(), new Third()];
    for (const b of bases) {
        const item = new Item("i" + out.length);
        out += b.half(3) + "," + b.text("x") + "," + b.size(item) + "," + b.count(1, 2.5) + "," + b.len([1, 2]) + "," + b.same(new Part()) + ";";
    }

    print(out);
    assert(out == "1.5,base x,2,2,2,false;0.75,part x,20,4,6,true;3,third string,20,4,6,true;", "through the base");
    assert(new Part().half() == 1 && new Part().text(undefined) == "part none" && new Part().size({ n: 4 }) == 40, "by itself");
    const n: Of<number> = new OfNumber();
    const t: Of<string> = new OfText();
    assert(n.show(2.5) == "n2.5" && t.show("z") == "tz", "of a generic base");
    let all = "";
    const makers: (typeof Base)[] = [Base, Part];
    for (const k of makers) all += k.make(2) + " ";
    assert(all == "2 p2 ", "a static one");
    print("done.");
}

main();
