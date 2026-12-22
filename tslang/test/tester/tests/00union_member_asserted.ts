// One of a union's members asked of it by an assertion, for every kind of member beside a class (#2394): the cast was
// made for every member, so one that could not be made refused the whole. A value of another member is a TypeError.
class D { constructor(public n: number) {} }
class C { constructor(public s: string) {} m() { return this.s + "!"; } }
interface P { a: number; b?: string }
type Sh = { k: "a"; x: number } | { k: "b"; y: string };
type Pair = [number, string];

let which = 0;

function ints(d: boolean): number[] | D { return d ? new D(1) : [1, 2, 3]; }
function strs(d: boolean): string[] | D { return d ? new D(1) : ["a", "b"]; }
function rows(d: boolean): number[][] | D { return d ? new D(1) : [[1, 2], [3]]; }
function pair(d: boolean): Pair | D { return d ? new D(1) : [1, "t"]; }
function objs(d: boolean): P[] | D { return d ? new D(1) : [{ a: 1 }, { a: 2, b: "q" }]; }
function inst(d: boolean): C | D { return d ? new D(1) : new C("c"); }
function shape(d: boolean): Sh | D { return d ? new D(1) : { k: "a", x: 1 }; }

function threw(f: () => void): boolean {
    try {
        f();
    } catch (e) {
        return true;
    }

    return false;
}

function reads() {
    assert((ints(false) as number[]).map(e => e / 2).join() == "0.5,1,1.5");
    assert((strs(false) as string[]).join("-") == "a-b");
    assert((rows(false) as number[][])[0][1] / 4 == 0.5);
    assert((objs(false) as P[]).length == 2);
    assert((objs(false) as P[])[1].b == "q");
    assert((inst(false) as C).m() == "c!");

    const p = pair(false) as Pair;
    assert(p[0] / 2 == 0.5 && p[1] == "t");

    const s = shape(false) as Sh;
    assert(s.k === "a" && s.x / 2 == 0.5);
}

function writes() {
    const v: number[] | D = ints(false);
    const r = v as number[];
    r.push(7.5);
    assert((v as number[]).length == 4);
    assert((v as number[])[3] == 7.5);

    const t: string[] | D = strs(false);
    (t as string[])[0] = "zz";
    assert((t as string[]).join() == "zz,b");
}

function others() {
    // the class asked of the union that holds it, beside an array or a tuple
    assert((ints(true) as D).n == 1);
    assert((pair(true) as D).n == 1);
    assert((shape(true) as D).n == 1);

    // a member it does not hold
    assert(threw(() => { which += (ints(true) as number[]).length; }));
    assert(threw(() => { which += (strs(true) as string[]).length; }));
    assert(threw(() => { which += (pair(true) as Pair)[0]; }));
    assert(threw(() => { which += (inst(true) as C).s.length; }));
    assert(threw(() => { which += (ints(false) as D).n; }));
    assert(which == 0);
}

reads();
writes();
others();
print("done.");
