// a declared class's method of several signatures that can't be merged into one (one has type parameters): only the
// first is used, and a warning says so (TSLANG 233)
declare class D {
    m<T>(x: T): string;
    m(x: string): string;
}

function main() {
    print("done.");
}
