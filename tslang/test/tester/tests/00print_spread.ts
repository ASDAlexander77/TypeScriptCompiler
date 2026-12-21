// `print(...xs)`: what is spread is printed, each value as an argument of its own, as console.log does (#2030: it added
// nothing - `print(...a)` printed an empty line). Expected:
//   1 x / a 2 3 / 2 3 b / c d / (empty line) / [ 1, 2 ] s { k: 1 }
function f(...a: any[]) { print(...a); }
function main() {
    f(1, "x");
    const xs = [2, 3];
    print("a", ...xs);
    print(...xs, "b");
    const none: number[] = [];
    print("c", ...none, "d");
    print(...none);
    print(...[[1, 2], "s"], { k: 1 });
    print("done.");
}
