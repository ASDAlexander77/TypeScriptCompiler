// A `const` function that calls itself, beside top-level code, called from the module's other functions (#1715)

const down = (n: number): number => n > 0 ? down(n - 1) : 7;
const written: (n: number) => number = (n) => n > 0 ? written(n - 1) : 8;
const expression = function (n: number): number {
    return n > 0 ? expression(n - 1) : 9;
};
const inner = (n: number): number => {
    const next = () => n > 0 ? inner(n - 1) : 10;
    return next();
};

const even = (n: number): boolean => n == 0 ? true : odd(n - 1);
const odd = (n: number): boolean => n == 0 ? false : even(n - 1);

const arrow = (n: number) => down(n);

function declared(n: number) {
    return down(n) + written(n) + expression(n) + inner(n);
}

class Caller {
    call() {
        return down(2);
    }
}

assert(down(3) == 7, "itself");
assert(arrow(3) == 7, "an arrow");
assert(declared(3) == 34, "a function");
assert(new Caller().call() == 7, "a method");
assert(even(4) && !odd(4), "two that call each other");
const alias = down;
assert(alias(1) == 7, "as a value");
print("done.");
