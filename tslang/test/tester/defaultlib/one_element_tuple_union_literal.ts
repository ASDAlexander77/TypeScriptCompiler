// An array literal given to a union of one-element tuple types (#2050): `["dup"]` for `["add"] | ["dup"]`, each member
// an array of its literal - the member whose literal the value is. It was "'ts.Cast' op ... can't be stored".
type Instr = ["push", number] | ["add"] | ["dup"];
type Word = ["add"] | ["dup"];

function run(prog: Instr[]) {
    const stack: number[] = [];
    for (const i of prog) {
        if (i[0] == "push") stack.push(i[1]);
        else if (i[0] == "add") stack.push(stack.pop()! + stack.pop()!);
        else stack.push(stack[stack.length - 1]);
    }
    return stack.join();
}

function main() {
    assert(run([["push", 2], ["dup"], ["add"], ["push", 1]]) == "4,1", "program");
    const w: Word = ["dup"];
    const v: Word = ["add"];
    assert(w[0] == "dup" && v[0] == "add" && w.length == 1, "one member each");
    const ws: Word[] = [["add"], ["dup"], ["add"]];
    assert(ws.map((x) => x[0]).join() == "add,dup,add", "array of them");
    print("done.");
}
