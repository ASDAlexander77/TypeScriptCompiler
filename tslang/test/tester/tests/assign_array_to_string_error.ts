// TSLANG_ISSUES 263: a string[] given to a string variable was turned into its comma-joined text;
// TypeScript rejects it (TS2322). A template or `+` with a string still converts it.
function main() {
    const names: string[] = ["a", "b"];
    let s: string = names;
    print(s);
}
