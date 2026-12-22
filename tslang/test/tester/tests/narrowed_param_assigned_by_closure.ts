// #2093, a parameter: gc and rc only, -mm=own refuses a captured parameter given a new value (20819)

function parameter(q: number | string) {
    const change = () => { q = 3; };
    if (typeof q == "number") {
        change();
        assert(q == 3, "a parameter");
    }
}

function main() {
    parameter(1);
    print("done.");
}
