// -mm=own: a generator with no type written has no return() and throw() (the value return() is given is lent, and its
// result would keep it); the error says to write its type (#2020). `function* g(): Generator<number>` has both
// (00generator_return_throw.ts).
function* g() {
    let i = 0;
    while (true) yield i++;
}

function main() {
    const it = g();
    print(it.next().value);
    it.throw("boom");
}
