// An Error's `stack` against the real default library, under the JIT: its frames are named by tslang's
// __tslang_stack_text (jit.cpp), which the library's DLL finds in tslang. The first line is toString()'s, the
// library's own frames (the capture, Error's constructors) are left out, and the program's frames are named.
function makeError(): Error {
    return new RangeError("deep");
}

function main() {
    const e = makeError();
    const lines = e.stack.split("\n");
    assert(lines[0] == "RangeError: deep", "the first line: " + lines[0]);
    assert(lines.length > 1, "frames");
    assert(e.stack.indexOf("    at main") >= 0, "main is named: " + e.stack);
    assert(e.stack.indexOf("constructor") < 0, "no constructor of the library's: " + e.stack);
    print("done.");
}
