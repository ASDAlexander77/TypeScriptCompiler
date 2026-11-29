// a declared class's method of several signatures: only the first is used, and a warning says so (TSLANG 233)
declare class D {
    m(x: number): string;
    m(x: string): string;
}

function main() {
    print("done.");
}
