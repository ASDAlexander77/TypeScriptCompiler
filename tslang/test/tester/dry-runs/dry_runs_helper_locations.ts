// Code the compiler makes from its own TypeScript (an `any` unboxed: parsePartialStatements) beside this file's: a
// location is kept by its file, the text it is in and its position (cheap dry runs 1c), so a node of the helper's
// text and one of this file at the same offset never share one. The error below is reported where it is, in this
// file (test-dry-runs-helper-locations).

function unboxed(a: any): number {
    const n = a as number;
    const s = a as string;
    return n + s.length;
}

function main() {
    const v: any = 5;
    print(unboxed(v));
    const wrong: string = 7;
}
