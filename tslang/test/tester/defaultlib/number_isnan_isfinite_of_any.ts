// Number.isNaN / Number.isFinite of an `any` or `unknown` do not convert it: a string is neither NaN nor finite. Under
// -mm=own it was converted, `Number.isNaN("x")` true (#2082); and an `any` holding an integer was no number to the
// helper, `Number.isFinite(<any>5)` false (#2086)
function main() {
    const x: any = "x";
    const n: any = NaN;
    const i: any = 1 / 0;
    const five: any = 5;
    const u: unknown = 7;
    assert(!Number.isNaN(x) && !Number.isNaN("y" as any), "a string is not NaN");
    assert(Number.isNaN(n) && Number.isNaN(NaN) && !Number.isNaN(1), "NaN is");
    assert(!Number.isNaN(five) && !Number.isNaN(u), "an integer is not NaN");
    assert(!Number.isFinite(x) && !Number.isFinite(i), "neither a string nor infinity is finite");
    assert(Number.isFinite(five) && Number.isFinite(u) && Number.isFinite(<any>2.5), "a number is finite");
    print("ALL DONE");
}
