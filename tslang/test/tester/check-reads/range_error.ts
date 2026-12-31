// @check-reads true
// a RangeError with the default library, without --check-reads
function at(a: number[], i: number) { return a[i]; }
function main() {
    try {
        console.log(at([1, 2, 3], 2));
        console.log(at([1, 2, 3], 3));
    } catch (e) {
        if (e instanceof RangeError) console.log(e.message);
    }
    console.log("done.");
}
main();
