// A generator with no type written given as one of a wider type (#3092), closed when a loop over it is left early (#3101), and given
// what next() sends (#3100). (The interfaces are the default library's)
type IterateResult<T> = { value: T, done: boolean };
interface Generator<T = unknown, TReturn = any, TNext = any> {
    next: (value?: TNext) => IterateResult<T>;
    return?: (value: T) => IterateResult<T>;
    throw?: (e: any) => IterateResult<T>;
    __close?: () => void;
}
interface Iterable<T> { next: () => IterateResult<T>; return?: (value?: T) => IterateResult<T>; __close?: () => void; }

let closed = 0;
function* words() { yield "b" + 1; yield "c"; }
function* halves() { try { for (let i = 0; i < 9; i++) yield i + 0.5; } finally { closed++; } }

function joined(it: Generator<number | string>): string { let s = ""; for (const v of it) s += typeof v === "string" ? v + ";" : "n;"; return s; }
function sum(it: Generator<number | null>): number { let s = 0; for (const v of it) { if (v === null) continue; s += v; if (s > 3) break; } return s; }
function all(it: Iterable<number | string>): number { let n = 0; for (const v of it) n++; return n; }

class Base { *items(): Generator<number | string> { yield 1; } }
class Derived extends Base { *items() { yield "x" + 2; yield "y"; } }

// `return` of a call that gives nothing (#3102)
let ended = 0;
function note() { ended++; }
function* noted() { yield 1; return note(); }
function* notedEarly(n: number) { if (n > 2) return note(); yield n; }

function main() {
    for (let i = 0; i < 50; i++) {
        const g: Generator<number | string> = words();
        assert(joined(g) == "b1;c;", "texts as a number | string");
        assert(joined(words()) == "b1;c;", "given for a parameter");
        assert(sum(halves()) == 4.5, "numbers as a number | null");
        assert(closed == i + 1, "left early");
        assert(all(words()) == 2, "as an Iterable");
        const bases: Base[] = [new Base(), new Derived()];
        let s = ""; for (const b of bases) s += joined(b.items()); assert(s == "n;x2;y;", "an override");
    }

    let c = 0; for (const v of noted()) c += v; for (const v of notedEarly(1)) c += v; for (const v of notedEarly(3)) c += 10;
    assert(c == 2 && ended == 2, "return of a call that gives nothing");
    print("done.");
}

main();
