// A value of type `object` read by `as`: an object type, a class, an interface, an array, a union, a function (#3105)
interface I { a: string }
class C { a: string; constructor() { this.a = "c" + 1; } m() { return this.a; } }
class D extends C { n = 2; }
type Shape = { a: string } | { b: number };
class Holder { v: object | null = null; }

function literal(i: number): object { return { a: "k" + i, n: 1.5 }; }
function instance(): object { return new D(); }
function list(): object { return [1, 2, 3]; }
function call(): object { return () => 5; }
function maybe(i: number): object | null { return i > 0 ? { a: "m" + i } : null; }
function up(o: object) { (o as { n: number }).n++; }

function main()
{
    for (let i = 0; i < 20; i++)
    {
        const q = literal(i) as { a: string, n: number };
        assert(q.a == "k" + i && q.n == 1.5, "an object type");
        const x = { n: 1.5 }; up(x); up(x);
        assert(x.n == 3.5, "the object itself");
        const d = instance();
        assert((d as C).m() == "c1" && (d as D).n == 2, "a class");
        assert((literal(i) as I).a == "k" + i, "an interface");
        const xs = list() as number[];
        assert(xs.length == 3 && xs[1] == 2, "an array");
        const s = literal(i) as { a: string, n: number } | null;
        assert(s !== null && s.a == "k" + i, "one that may be null");
        assert((call() as () => number)() == 5, "a function");
        const t = maybe(1) as { a: string };
        assert(t.a == "m1" && (maybe(0) as { a: string } | null) === null, "of an object | null");
        const h = new Holder(); h.v = { a: "h" + i };
        assert((h.v as { a: string }).a == "h" + i, "a field");
    }

    print("done.");
}

main();
