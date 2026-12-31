// @check-reads
// (no value: true) an element read past the array's end stops the program, without --check-reads
function at(a: number[], i: int) { return a[i]; }
function main() {
    const n: number[] = [];
    for (let i = 0; i < 4; i++) n.push(i + 0.5);
    print("printed before", at(n, 3));
    print("not reached", at(n, 4));
}
