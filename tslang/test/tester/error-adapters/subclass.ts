// A program's own error classes, read through any, thrown as what they are and as the library's Error: that one is
// boxed with the library's adapter, which finds the program's by the object. NotAnError only has such a name.
class MyError extends Error {
    public code: number;

    constructor(message: string, code: number) {
        super(message);
        this.name = "MyError";
        this.code = code;
    }

    public toString(): string {
        return `MyError ${this.code}: ${this.message}`;
    }
}

class DeeperError extends MyError {
    public where = "deep";
}

class MyRangeError extends RangeError {
    public limit = 10;
}

class NotAnError {
    public message = "not an error";
    public extra = 3;

    public toString(): string {
        return "NotAnError";
    }
}

function read(e: any, own: string): void {
    console.log(e["name"], "|", e["message"], "|", e[own], "|", e[own.substring(0, 2) + own.substring(2)]);
    console.log("  in", "message" in e, "name" in e, own in e, "nope" in e);
    for (const k in e) {
        console.log("  key", k, e[k] === undefined);
    }

    console.log("  keys", Object.keys(e).length);
    e["message"] = "written";
    console.log("  written", e["message"], e.toString(), `${e}`);
    try {
        e[own + "s"] = 1;
        console.log("  not refused");
    } catch (x) {
        console.log("  refused", (<Error>x).name, (<Error>x).message);
    }

    console.log("  is", e instanceof Error, e instanceof MyError, e instanceof RangeError);
}

function throwAndRead(what: string, own: string, act: () => void): void {
    console.log(what);
    try {
        act();
    } catch (e: any) {
        read(e, own);
    }
}

function main() {
    throwAndRead("MyError", "code", () => { throw new MyError("mine", 5); });
    throwAndRead("DeeperError", "where", () => { throw new DeeperError("deeper", 6); });
    throwAndRead("MyRangeError", "limit", () => { throw new MyRangeError("far"); });
    throwAndRead("NotAnError", "extra", () => { throw new NotAnError(); });
    throwAndRead("MyError as Error", "code", () => { const e: Error = new MyError("mine", 7); throw e; });
    throwAndRead("DeeperError as Error", "where", () => { const e: Error = new DeeperError("deeper", 8); throw e; });
    throwAndRead("MyRangeError as RangeError", "limit", () => { const e: RangeError = new MyRangeError("far"); throw e; });

    const boxed: any = <Error>new MyError("boxed", 9);
    read(boxed, "code");
    boxed["code"] = 10;
    console.log(boxed["code"], boxed);
    console.log("ALL DONE");
}
