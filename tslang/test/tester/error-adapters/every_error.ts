// Each Error class of the default library, thrown and read through any: every way a program asks one for its keys, by
// a key written in the program and by one made while it runs, and what is refused. Its frames are not printed (`stack`).
let made = 0;

// a key the compiler does not know
function key(text: string): string {
    made++;
    return text.substring(0, 1) + text.substring(1);
}

function refused(what: string, act: () => void): void {
    try {
        act();
        console.log("  not refused:", what);
    } catch (x) {
        console.log("  refused:", what, "-", (<Error>x).name, "-", (<Error>x).message);
    }
}

function read(e: any): void {
    console.log(e["name"], "|", e["message"], "|", e["nope"] === undefined);
    console.log("  in", "message" in e, "line" in e, "cause" in e, "toString" in e, "nope" in e);
    console.log("  in, made", key("message") in e, key("line") in e, key("nope") in e);
    let keys = "";
    for (const k in e) {
        keys += " " + k + (e[k] === undefined ? " (undefined)" : "");
    }

    console.log("  for", keys);
    console.log("  keys", Object.keys(e).length, Object.keys(e).join());
    console.log("  made", e[key("name")], e[key("message")], e[key("nope")] === undefined, e[made] === undefined);

    e["message"] = "written";
    console.log("  message", e["message"], e.toString());
    e[key("message")] = key("written again");
    console.log("  message", e["message"], e.toString());
    e["line"] = 12;
    console.log("  line", e["line"], "line" in e, Object.keys(e).length);
    e["line"] = undefined;
    console.log("  line", e["line"], "line" in e, Object.keys(e).length);
    e["line"] = 13;
    refused("a string to a number", () => { e["line"] = "twelve"; });
    refused("a string to a number, made", () => { e[key("line")] = key("twelve"); });
    refused("a number to a string", () => { e["message"] = 5; });
    refused("a missing key", () => { e["nope"] = 1; });
    refused("a missing key, made", () => { e[key("nope")] = "x"; });
    refused("a method", () => { e["toString"] = 1; });
    refused("delete", () => { delete e["message"]; });
    refused("delete, made", () => { delete e[key("nope")]; });
    console.log("  after", e["message"], e["line"], Object.isFrozen(e), Object.isSealed(e), Object.isExtensible(e));
    console.log(e);
}

function throwAndRead(act: () => void): void {
    try {
        act();
    } catch (e: any) {
        read(e);
    }
}

function main() {
    throwAndRead(() => { throw new Error("an error"); });
    throwAndRead(() => { throw new RangeError("a range error", { cause: { why: "far" } }); });
    throwAndRead(() => { throw new TypeError("a type error", "file.ts", 7); });
    throwAndRead(() => { throw new SyntaxError("a syntax error"); });
    throwAndRead(() => { throw new URIError("a uri error"); });
    throwAndRead(() => { throw new ReferenceError("a reference error"); });
    throwAndRead(() => { throw new EvalError("an eval error"); });
    throwAndRead(() => { throw new AggregateError([1, "two"], "an aggregate error"); });
    throwAndRead(() => { throw new SuppressedError("newer", 2, "a suppressed error"); });
    throwAndRead(() => { throw new Error(); });

    // no error at all, boxed as one
    const nothing: Error | null = null;
    const none: any = <Error>nothing;
    console.log(Object.keys(none).length);
    refused("a read of null", () => { console.log(none["message"]); });
    refused("a write of null", () => { none["message"] = "x"; });
    console.log(made);
    console.log("ALL DONE");
}
