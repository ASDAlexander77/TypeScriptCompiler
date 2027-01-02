// an interface implemented by a class further up than the nearest one (#3068), and methods that give a class where the
// interface gives an interface or a base class, the interface itself too (#3063)
interface Named { id(): string }
class Root implements Named { id() { return "root"; } }
class Middle extends Root { }
class Leaf extends Middle { }
class Deep extends Leaf { id() { return "deep"; } }

interface Scalable<T> { scale(k: number): T }
abstract class Shape implements Named { abstract area(): number; id() { return "shape"; } }
class Rect extends Shape implements Scalable<Rect> {
    w = 1;
    area() { return this.w * this.w; }
    scale(k: number) { const r = new Rect(); r.w = this.w * k; return r; }
}
class Square extends Rect {
    side = 5;
    scale(k: number): Square { const r = new Square(); r.w = this.w * k; r.side = k; return r; }
}

interface Cloneable { clone(): Cloneable; id(): string }
class P implements Cloneable { clone(): P { return new P(); } id() { return "P"; } }
class K extends P { clone(): K { return new K(); } id() { return "K"; } }

interface Zoo { make(): Named; find(k: string): Named | undefined; any(): Named | null; base(): Root; }
class Keeper implements Zoo {
    make() { return new Leaf(); }
    find(k: string) { return new Deep(); }
    any() { return new Deep(); }
    base() { return new Deep(); }
}

interface Chain { next: Chain | null; add(v: number): Chain; sum(): number }
class Link implements Chain {
    next: Chain | null = null;
    v = 0;
    add(v: number): Link { const n = new Link(); n.v = v; n.next = this; return n; }
    sum(): number { return this.v + (this.next ? this.next.sum() : 0); }
}

interface Query<T> { where(k: T): Query<T>; all(): T[] }
class List<T> implements Query<T> { xs: T[] = []; where(k: T): List<T> { this.xs.push(k); return this; } all() { return this.xs; } }

function main() {
    const names: Named[] = [new Root(), new Middle(), new Leaf(), new Deep()];
    let all = "";
    for (const n of names) all += n.id() + " ";
    assert(all == "root root root deep ", "every level");

    const shape: Named = new Square();
    assert(shape.id() == "shape" && new Square().scale(3).side == 3, "two interfaces");
    const scaled: Scalable<Rect>[] = [new Rect(), new Square()];
    assert(scaled[0].scale(2.5).area() == 6.25 && !(scaled[0].scale(2) instanceof Square) && scaled[1].scale(2) instanceof Square, "a subclass given");

    const cs: Cloneable[] = [new P(), new K()];
    assert(cs[0].clone().id() == "P" && cs[1].clone().clone().id() == "K", "the interface itself");

    const z: Zoo = new Keeper();
    assert(z.make().id() == "root" && z.find("x")!.id() == "deep" && z.any()!.id() == "deep" && z.base().id() == "deep", "made");

    const l: Chain = new Link();
    assert(l.add(1).add(2).add(3).sum() == 6, "chained");
    const q: Query<number> = new List<number>();
    const s: Query<string> = new List<string>();
    assert(q.where(1).where(2).all().length == 2 && s.where("a").all()[0] == "a", "fluent");
    print("done.");
}
main();
