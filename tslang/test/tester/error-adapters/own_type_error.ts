// A script's own top-level name TypeError: what an adapter throws is the library's TypeError all the same, in the
// adapter the library has and in the one made here.
const TypeError = SyntaxError;

function read(e: any): void {
    for (const k in e) {
        console.log(" ", k, `${e[k]}`);
    }

    try {
        e["nokey"] = 1;
    } catch (x) {
        console.log("  a write of a key it has not got:", (<Error>x).name);
    }
}

try {
    throw new RangeError("library");
} catch (e) {
    read(e);
}

try {
    throw new TypeError("the program's");
} catch (e) {
    read(e);
}

console.log("ALL DONE");
