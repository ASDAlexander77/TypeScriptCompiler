// --check-reads: an element read past the array's end stops the program (a RangeError with the default library)
function first(a: number[]) { return a[0]; }
function at(a: number[], i: int) { return a[i]; }
function main() {
    const n: number[] = [];
    for (let i = 0; i < 4; i++) n.push(i + 0.5);
    print("printed before", first(n), at(n, 3));
    print("not reached", at(n, 4));
}
