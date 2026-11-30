// TSLANG 233: `const S = Symbol; S("x")` is `Symbol("x")` (a symbol is still made at compile time): it was "not a
// function to call: a value of type 'symbol'".
function main() {
    const S = Symbol;
    const a = S("x");
    const b = S("x");
    assert(a !== b && a.toString() == "Symbol(x)" && a.description == "x");
    print("done.");
}
