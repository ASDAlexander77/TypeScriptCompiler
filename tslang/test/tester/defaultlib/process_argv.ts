// process.argv() gives the program and its own arguments - `first`, `two words`, `--third` - under the JIT as for an
// executable: under the JIT it gave tslang's command line, options included (#1737).
function main() {
    const args = process.argv();
    print(args.join("|"));
    assert(args.length == 4, "the program and its three arguments");
    assert(args[0].includes("test") || args[0].endsWith("process_argv.ts"), "the program");
    assert(args[1] == "first", "the first argument");
    assert(args[2] == "two words", "an argument with a space");
    assert(args[3] == "--third", "an argument that starts with -");
    print("done.");
}
