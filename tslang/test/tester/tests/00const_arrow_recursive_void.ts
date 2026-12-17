// a `const` arrow that calls itself: of no value (#1750), and written with `as` (#1751)
function main() {
    let count = 0;
    const go = (n: number) => {
        count++;
        if (n > 0) {
            go(n - 1);
        }
    };
    go(2);
    assert(count == 3, "no value");

    const depth = ((n: number) => (n < 2 ? n : depth(n - 1) + 1)) as (n: number) => number;
    assert(depth(5) == 5, "as");
    print("done.");
}
