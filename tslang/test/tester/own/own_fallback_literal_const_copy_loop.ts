// -mm=own --own-fallback=count: a local declared from a constant array literal (a copy of the constant array) and put
// into another literal three times: counted as one declared from any array literal - rc's retain where it is declared
// is not kept, own's copy has its owner already. Looped: that retain kept leaked every round's array.
function round(i: number): number {
    const x = [0, 1, 2, 3, 4, 5, 6, 7];
    for (let k = 0; k < 2000; k++) { x.push(k); }
    const a = [x, x, x];
    return a[0][1] + a[2].length + i;
}
function main() {
    let total = 0;
    for (let i = 0; i < 30000; i++) { total += round(i); }
    print(total);
}
