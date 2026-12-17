// #1763: an integer that is none of those the written type names is refused; it was stored
function main() {
    let x: 0 | 4 = 0;
    x = 3;
    print(x);
}
