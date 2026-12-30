// -mm=own: a closure stored as another function type is moved there: a use after it is said to be one, of the name in the program.
// It was "a value of type '!ts.bound_func<...>'", or "one returns a value and the other does not" (#2715)
function main() {
    let k = 1;
    const cap = () => k++;
    const hs: (() => void)[] = [cap];
    hs[0]();
    const u: () => number | string = cap;
    print(`${u()}`);
}
