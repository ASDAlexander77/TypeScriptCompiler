// #1763: a number that is none of those the written type names is refused; it was stored
function main() {
    let x: 1.25 | 2.1 = 1.25;
    x = 3.5;
    print(x);
}
