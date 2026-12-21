// reduce/reduceRight of an array of objects with an initial value (#2022): under -mm=own the library's branch that starts
// from the first element (no initial value) borrowed it and was refused in the library's body even when an initial
// value was given; it is not made for objects under own now (the compiler says so at a call with no initial value)
class V { constructor(public n: number) {} }

function main() {
    const vs = [new V(1), new V(3), new V(2)];
    const sum = vs.reduce((a, b) => new V(a.n + b.n), new V(0));
    assert(sum.n == 6, "reduce of objects into a new one");
    const back = vs.reduceRight((a, b) => new V(a.n * 10 + b.n), new V(0));
    assert(back.n == 231, "reduceRight");
    const total = vs.reduce((t, v) => t + v.n, 0);
    assert(total == 6, "into a number");
    const names = vs.reduce((s, v, i) => s + (i > 0 ? "," : "") + v.n, "");
    assert(names == "1,3,2", "into a string, with the index");
    assert([1, 2, 3].reduce((a, b) => a + b) == 6, "numbers with no initial value");
    assert(["a", "b"].reduce((a, b) => a + b) == "ab", "strings with no initial value");
    print("done.");
}
