// An argument computed before the one that is a yield does not outlive it. (A yield after names and constants
// only, `print(yield 1)`, is made: #2336)
function first() {
    return 1;
}

function* gen() {
    print(first(), yield 1);
}

function main() {
    for (const v of gen()) print(v);
}
