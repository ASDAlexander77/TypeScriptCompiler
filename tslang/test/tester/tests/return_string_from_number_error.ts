// A string returned from a function that returns a number is an error, as an assignment of one to the other
// is (TS2322): it was converted, and "s" became NaN.
function g(): number {
    return "s";
}

function main() {
    g();
}
