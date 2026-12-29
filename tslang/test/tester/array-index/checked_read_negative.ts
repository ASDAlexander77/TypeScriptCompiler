// --check-reads: an element read at a negative index stops the program
function at(a: string[], i: int) { return a[i]; }
function main() {
    const s: string[] = ["a", "b"];
    print("printed before", at(s, 0));
    print("not reached", at(s, -1));
}
