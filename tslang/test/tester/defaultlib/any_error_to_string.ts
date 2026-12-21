// String(e), `${e}` and print(e) of an `any` that holds an Error - `catch (e: any)` (#2039). Under -mm=own, which reads
// no `any` by key, the text was the `any` unboxed as a string: "Can't cast from any type" for every object.
class AppError extends Error {
    constructor(msg: string) {
        super(msg);
        this.name = "AppError";
    }
}

function text(a: any): string {
    return String(a);
}

function main() {
    try {
        throw new AppError("x");
    } catch (e: any) {
        assert(String(e) == "AppError: x", "String of a caught subclass");
        assert(`${e}` == "AppError: x", "template");
        print(e);
    }

    try {
        throw new Error("y");
    } catch (e: any) {
        assert(String(e) == "Error: y", "String of a caught Error");
    }

    const a: any = new AppError("z");
    assert(text(a) == "AppError: z" && "" + a == "AppError: z", "an any variable");
    assert(text(5) == "5" && text("s") == "s" && text(true) == "true" && text(null) == "null" && text(undefined) == "undefined", "primitives");
    print("done.");
}
