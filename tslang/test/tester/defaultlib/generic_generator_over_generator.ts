// A generic function of two type parameters over an Iterable<T> given a generator, its callback's parameter untyped
// (#2052): `mapIt(naturals(), x => x * x)`. Iterable<number>, made inside the call while U was not known yet, kept U as
// an argument of its own and was "generic" for good: "variable '.a' is referencing generic type".
function* naturals(): Generator<number> { let i = 1; while (i < 4) yield i++; }
function* words() { yield "a"; yield "bc"; }
function* mapIt<T, U>(it: Iterable<T>, f: (x: T) => U) { for (const x of it) yield f(x); }
function mapAll<T, U>(it: Iterable<T>, f: (x: T) => U): U[] { const r: U[] = []; for (const x of it) r.push(f(x)); return r; }

function main() {
    assert([...mapIt(naturals(), x => x * x)].join(",") == "1,4,9", "generator of a generator");
    assert(mapAll(naturals(), x => x + 0.5).join(",") == "1.5,2.5,3.5", "array of a generator");
    assert(mapAll(words(), w => w.length).join(",") == "1,2", "strings to numbers");
    assert([...mapIt(mapIt(naturals(), x => "n" + x), s => s + "!")].join(",") == "n1!,n2!,n3!", "nested");
    print("done.");
}
