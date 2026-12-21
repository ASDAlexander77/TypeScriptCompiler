// a value's method, unbound, compared with undefined: it is a function, never undefined; the comparison did not legalize
// (#2081)
function main() {
    assert(!((1234567.891).toLocaleString === undefined), "method is there");
    assert((2).toFixed !== undefined, "toFixed is there");
    assert(!("s".toUpperCase == null), "string method is there");
    print("ALL DONE");
}
