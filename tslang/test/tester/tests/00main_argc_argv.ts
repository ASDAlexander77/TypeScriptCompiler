// The C entry point's shape: `argv` as a `Ref<string>` is C's `char **` itself (a `string[]` is a
// (data, length) pair, which a C runtime does not pass). The JIT used to refuse any `main` with
// parameters or a result; it now calls it through a thunk that passes the program arguments and
// takes the result as the exit code. The exit code is 0 here, because the runner requires it.
// argv[0] is the program - the input file under the JIT, the executable when compiled - so only
// its presence is checked.
function main(argc: int, args: Ref<string>): int {
    assert(argc >= 1, "argc");
    assert(Deref(args[0]).length > 0, "argv[0]");

    // C's text is made a string of the program's own on the way in: its length is right (#2424)
    const name = Deref(args[0]);
    const text: Ref<char> = <Ref<char>>name;
    let count = 0;
    while (Deref(text[count]) != <char>0) {
        count++;
    }

    assert(name.length == count, "argv[0]'s length");
    assert((name + "!").length == count + 1, "argv[0] in a string");
    print("done.");
    return 0;
}
