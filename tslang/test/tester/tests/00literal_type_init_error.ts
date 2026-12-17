// #1763: one value of the choice is none of those the written type names
function f(b: boolean) {
    let x: 1.25 | 2.1 = b ? 1.25 : 3.5;
    return x;
}
function main() {
    print(f(false));
}
