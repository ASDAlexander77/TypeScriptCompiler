// -mm=own: `x`, declared from an array literal, is moved into the first element of `a` and used again for the second:
// plain own refuses it. With --own-fallback=count it is counted (rc's ops, less the retain rc gives the literal where it
// is declared: own's literal has its owner already).
function main() {
    const x: number[] = [1, 2, 3];
    const a = [x, x];
    print(a[0].length + a[1].length);
}
