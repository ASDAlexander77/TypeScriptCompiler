// `@dllimport("name.so") declare function`: the library is loaded and the function found in it when the
// program starts (#2484). Functions whose results are exact: the library's cbrt and hypot may be an ulp off.

@dllimport("libm.so.6")
declare function floor(x: number): number;

@dllimport("libm.so.6")
declare function fmax(x: number, y: number): number;

@dllimport("libm.so.6")
declare function ldexp(x: number, exponent: int): number;

function main() {
    assert(floor(2.5) == 2, "a function of the library");
    assert(fmax(3, 4) == 4, "with two arguments");
    assert(ldexp(1.5, 2) == 6, "with an integer argument");

    // taken as a value
    const whole = floor;
    assert(whole(-0.5) == -1, "through a function value");

    print("done.");
}
