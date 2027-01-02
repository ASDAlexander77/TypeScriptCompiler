// what is a class and an interface together (#3082), and the class of a value that may be missing (#3083)
interface Scalable<T> { scale(k: number): T; }
abstract class Base {
    name = "b"; private hidden = 3;
    abstract area(): number;
    get big() { return this.area() > 5; }
    show() { return this.name + this.hidden; }
}
class Rect extends Base implements Scalable<Rect> {
    w = 2;
    area() { return this.w * this.w; }
    scale(k: number) { const r = new Rect(); r.w = this.w * k; return r; }
}
type Both = Base & Scalable<Base>;
const s: Both = new Rect();
console.log(s.show(), s.big, s.scale(2).big);
s.name = "z";
console.log(s.show(), s instanceof Rect, JSON.stringify(s));
function areaOf(b: Base) { return b.area(); }
console.log(areaOf(s));
const held = new Map<string, Both>([["a", s]]);
console.log(held.get("a")!.scale(3).area(), held.get("a") instanceof Rect, held.get("b") instanceof Rect);

interface Sized { area(): number; }
class Square implements Sized { w = 2; area() { return this.w; } }
class Dot implements Sized { area() { return 1; } }
function width(x: Sized | null) { return x instanceof Square ? x.w : 0; }
console.log(width(null), width(new Square()), width(new Dot()));
function widthIf(x?: Sized) { if (x instanceof Square) return x.w; return 0; }
console.log(widthIf(), widthIf(new Square()), widthIf(new Dot()));
const all: Sized[] = [new Dot(), new Square()];
console.log(all.find((x) => x.area() > 1) instanceof Square, all.at(0) instanceof Square, all.pop() instanceof Square);
function ofObject(o: object | null, p?: object) { return [o instanceof Square, p instanceof Square].join(); }
console.log(ofObject(null), ofObject(new Square()), ofObject({ w: 1 }, new Square()));

// the keys of an `object` (#3085), and one held beside a class, in an `any` (#3087)
const o: object = { a: 1, b: undefined };
console.log("a" in o, "b" in o, "zz" in o);
function either(c: boolean): Square | object { return c ? new Square() : { z: 1 }; }
for (const c of [true, false]) { const a: any = either(c); for (const k in a) console.log(k, a[k]); }

// some of a union's types asserted (#3086)
function part(v: Square | Dot | number[] | string | null) { const p = v as Square | Dot; return p.area(); }
console.log(part(new Square()), part(new Dot()));
function texts(v: string | number | boolean) { const t = v as string | number; return typeof t; }
console.log(texts("s"), texts(2.5));
console.log("done.");
