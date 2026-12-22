// console.log of maps and sets of arrays and objects (#2134): what is inside is printed, compared with
// console_log_of_collections.expected
function main() {
    console.log(new Map<string, number[]>([["k", [1, 2]]]));
    console.log(new Map([[1, { a: "x" }]]));
    console.log(new Set([[1], [2]]), new Set(["q"]));
    print("done.");
}
