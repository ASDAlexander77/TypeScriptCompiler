// String append builder: a callee that keeps the very string it is given, then throws; the catch appends. The kept
// value stays "a" (the append copies into a fresh buffer). Not under -mm=own, which refuses a local given to a
// callee that keeps it.

const kept: string[] = [];
function keepAndThrow(v: string) {
    kept.push(v);
    throw "kept";
}

function main() {
    for (let round = 0; round < 3; round++) {
        let s = "";
        for (let i = 0; i < 100; i++) s += "a";
        try {
            keepAndThrow(s);
        } catch {
            s += "b";
        }
        assert(kept[kept.length - 1].length == 100 && s.length == 101 && s[100] == "b", "kept");
    }
    print("done.");
}
