// -mm=own --own-fallback=count: a local declared from an array literal and put into another literal three times
// (`[x, x, x]`): counted with rc's ops, but not the retain rc gives the literal where it is declared - rc makes a literal
// at zero, own's literal has its owner already. Looped: that retain kept leaked every round's array.
function round(i: number): number {
    const x: number[] = [i, 1, 2, 3, 4, 5, 6, 7];
    for (let k = 0; k < 2000; k++) { x.push(k); }
    const a = [x, x, x];
    return a[0][0] + a[2].length;
}
function main() {
    let total = 0;
    for (let i = 0; i < 30000; i++) { total += round(i); }
    print(total);
}
