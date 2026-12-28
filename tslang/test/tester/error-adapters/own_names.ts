// The program's own classes named as the default library's errors, where a program may have them (at the top level the
// name is refused): each is read by its own keys, not by those of the library's class of that name.
namespace NS {
    export class RangeError {
        public message = "in a namespace";
        public extra = 1;
    }

    export class TypeError extends Error {
        public extra = 2;
    }
}

namespace Other {
    export class Error {
        public own = 3;
    }
}

// (adds to the type of the library's class, not to its keys)
interface RangeError {
    zip: number;
}

function read(e: any): void {
    for (const k in e) {
        console.log(" ", k, `${e[k]}`);
    }

    console.log("  extra", "extra" in e, "stack", "stack" in e, "own", "own" in e, "zip", "zip" in e);
}

function throwAndRead(what: string, act: () => void): void {
    console.log(what);
    try {
        act();
    } catch (e) {
        read(e);
    }
}

function locals(): void {
    class RangeError {
        public message = "in a function";
        public extra = 4;
    }

    class TypeError extends Error {
        public extra = 5;
    }

    throwAndRead("a function's RangeError", () => { throw new RangeError(); });
    throwAndRead("a function's TypeError", () => { throw new TypeError("local"); });
}

throwAndRead("NS.RangeError", () => { throw new NS.RangeError(); });
throwAndRead("NS.TypeError", () => { throw new NS.TypeError("of NS"); });
throwAndRead("Other.Error", () => { throw new Other.Error(); });
locals();

// ...and the library's own, beside them
throwAndRead("Error", () => { throw new Error("library"); });
throwAndRead("RangeError", () => { throw new RangeError("library"); });
throwAndRead("TypeError", () => { throw new TypeError("library"); });
throwAndRead("a write of a key it has not got", () => {
    const e: any = new SyntaxError("library");
    e["nokey"] = 1;
});

console.log("ALL DONE");
