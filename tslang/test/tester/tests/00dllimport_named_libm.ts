// `@dllimport("name.so") declare function`: the library is loaded and the function found in it when the
// program starts (#2484).

@dllimport("libm.so.6")
declare function cbrt(x: number): number;

@dllimport("libm.so.6")
declare function hypot(x: number, y: number): number;

function main() {
    assert(cbrt(27) == 3, "a function of the library");
    assert(hypot(3, 4) == 5, "with two arguments");

    // taken as a value
    const root = cbrt;
    assert(root(8) == 2, "through a function value");

    print("done.");
}
