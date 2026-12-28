// Members merged into the library's Error are in its type, not in its objects: the keys are what the library's are.
interface Error {
    code?: number;
}

function read(e: any): void {
    for (const k in e) {
        console.log("  key", k);
    }

    console.log(Object.keys(e).length, "code" in e, e["code"] === undefined);
    try {
        e["code"] = 1;
        console.log("written", e["code"]);
    } catch (x) {
        console.log("refused", (<Error>x).name, (<Error>x).message);
    }
}

function main() {
    try {
        throw new Error("merged");
    } catch (e: any) {
        read(e);
    }

    try {
        throw new RangeError("merged too");
    } catch (e: any) {
        read(e);
    }

    console.log("ALL DONE");
}
