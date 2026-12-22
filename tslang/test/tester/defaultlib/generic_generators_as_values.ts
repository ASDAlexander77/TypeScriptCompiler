// Generic generators: a method called with two types (#2120), one held by a const (#2131), and an untyped generator given
// as an Iterable<T> beside a callback of T (#2132)
class Source {
    *values<T>(a: T[]): Generator<T> { for (const v of a) yield v; }
}

const mapped = function* <T, R>(it: T[], f: (x: T) => R) { for (const x of it) yield f(x); };

function* each<T, R>(it: Iterable<T>, f: (x: T) => R): Generator<R> { for (const x of it) yield f(x); }
function* two() { yield 1; yield 2; }

function main() {
    const s = new Source();
    let text = "";
    for (const v of s.values([1, 2])) text += v;
    for (const v of s.values(["a", "b"])) text += v;
    assert(text == "12ab", "a generic generator method of two types");

    text = "";
    for (const v of mapped([1, 2], x => x * 3)) text += v + ",";
    for (const v of mapped(["q"], x => x + "!")) text += v;
    assert(text == "3,6,q!", "a generic generator held by a const");

    let sum = 0;
    for (const v of each(two(), x => x * x)) sum += v;
    assert(sum == 5, "an untyped generator as an Iterable<T>");
    print("done.");
}
