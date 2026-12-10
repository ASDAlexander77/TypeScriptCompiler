// String append builder: a read that keeps nothing (`s.length`, a comparison, print) needs no reset - the
// buffer stays the builder's, the loop appends in place (the IR test looks for no capacity reset in it).

// a read whose comparison comes after an append to the same variable: not a safe read (the append may move the
// buffer the read took)
function compareAcrossAppend() {
    let s = "";
    for (let i = 0; i < 40; i++) s += "y";
    let same = 0;
    for (let i = 0; i < 100; i++) if (s == (s += "z")) same++;
    assert(same == 0 && s.length == 140, "compareAcrossAppend");
}

function main() {
    compareAcrossAppend();
    let s = "";
    let total = 0;
    let hits = 0;
    for (let i = 0; i < 100; i++) {
        s += "x";
        total += s.length;
        if (s == "xxx") hits++;
    }
    assert(total == 5050 && hits == 1 && s.length == 100, "reads");
    print(s.length);
    print("done.");
}
