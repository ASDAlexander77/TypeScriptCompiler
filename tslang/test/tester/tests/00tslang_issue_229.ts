// TSLANG 229: the "not yet" of 222-227 (2026-11-29).
// - `Object.is` of `any` or union operands was `===` (NaN was not NaN), and `Object.is(0, -0)` of integer literals
//   was true.
// - `Symbol().description` was "", not undefined.
// - An interface of one call signature naming another (`interface A { (x: number): B }`) was a plain function type:
//   a closure given to it lost what it captured (garbage, or a crash).
// - A function returning a closure given as one returning a function (`(x) => (s) => number`) was "'ts.Call' op
//   result type mismatch".
// - Callable interfaces naming each other (`interface P { (x: number): Q }`, `interface Q { (s: string): P }`): a
//   function given to one was "invalid cast".
// - Two functions reading each other as values (`return fb;`, `return fa;`) were "can't resolve name".
// - A `continue` in a finally of a try in a finally, reached from the inner try's `continue`, left the outer finally's
//   pad without ending it ("EH pads can't handle each other's exceptions", fuzzer seed 932231).

interface A { (x: number): B }
interface B { (s: string): number }

interface P { (x: number): Q }
interface Q { (s: string): P }

type Curried = (x: number) => (s: string) => number;

let trail = "";

function fa(x: number): Q { trail += "a" + x; return fb; }
function fb(s: string): P { trail += "b" + s; return fa; }

function va(): number { const g = vb; return 1; }
function vb(): number { const h = va; return 2; }

class V {
    x: number;
    constructor(x: number) { this.x = x; }
}

function continueInNestedFinally(): number {
    let steps = 0;
    for (let j = 0; j < 4; j++) {
        try {
            new V(j);
        } finally {
            try {
                if (j >= 0) { continue; }
            } finally {
                steps++;
                if (j % 2 == 1) { continue; }
            }
        }
    }

    return steps;
}

function main() {
    // Object.is
    const nanA: any = NaN;
    const nanB: any = NaN;
    assert(Object.is(nanA, nanB), "Object.is of any NaN");
    let u: number | string = NaN;
    assert(Object.is(u, NaN), "Object.is of a union NaN");
    assert(!Object.is(0, -0), "Object.is(0, -0)");
    assert(Object.is(-0, -0), "Object.is(-0, -0)");
    assert(Object.is("a", "a"), "Object.is of strings");
    const one: any = 1;
    const two: any = 2;
    assert(!Object.is(one, two), "Object.is of different any");

    // Symbol().description
    const s = Symbol();
    assert(s.description === undefined, "Symbol() has no description");
    assert(Symbol("x").description == "x", "Symbol(\"x\").description");

    // a callable interface naming another: a closure keeps its captures
    const a: A = (x: number) => (s: string) => x + s.length;
    assert(a(1)("qq") == 3, "callable interface returning a callable interface");
    const mk = (x: number): B => (s: string) => x * 10 + s.length;
    assert(mk(4)("abc") == 43, "closure returned as a callable interface");

    // a function returning a closure as a curried function type
    const f = (x: number) => (s: string) => x + s.length;
    const c: Curried = f;
    assert(c(2)("abc") == 5, "closure-returning function as a curried type");

    // callable interfaces naming each other (closures returning themselves: 00tslang_issue_229_self_closure.ts)
    const pf: P = fa;
    pf(5)("z")(6);
    assert(trail == "a5bza6", "mutual callable interfaces, named functions");

    // functions reading each other as values
    assert(va() + vb() == 3, "functions reading each other as values");

    // continue in a finally of a try in a finally
    assert(continueInNestedFinally() == 4, "continue in a nested finally");

    print("done.");
}
