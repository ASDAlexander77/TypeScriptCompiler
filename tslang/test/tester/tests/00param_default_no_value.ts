// a member of an `any` takes its pattern default when undefined; a parameter default of no value is undefined, and
// the parameter may be left out; a generator's defaults run at the call (#1911)
function thrower(): any { throw 1; }
function nothing(): void {}

function f({ x = 1, y = "d" }: any) { return x + ":" + y; }
function g({ x = thrower() }: any = {}) { return x; }
function* gen({ x = thrower() }: any = {}) { yield x; }
function h(x: number = (() => { throw 2; })()) { return x; }
function k(x: any = nothing()) { return x === undefined; }

function main() {
    assert(f({ y: "z" }) == "1:z" && f({ x: 7 }) == "7:d" && f({}) == "1:d", "any member defaults");

    let threw = 0;
    try { g(); } catch (e) { threw++; }
    try { gen(); } catch (e) { threw++; }
    try { h(); } catch (e) { threw++; }
    assert(threw == 3, "defaults run at the call");
    assert(g({ x: 5 }) == 5 && h(4) == 4, "given values");
    assert(k() && !k(3), "a default of no value is undefined");

    print("done.");
}
