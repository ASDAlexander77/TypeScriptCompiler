// Two casts of an array of objects to `any[]` in the top-level code: the element-by-element copy's counter was
// declared as a module global `.i`, and the second cast defined it again ("redefinition of symbol named '.i'",
// tsc's arrayConcatMap, `[].concat([{ a: 1 }], ...)`). The counter is a local of the copy.
const q = [{ a: 1 }, { a: 2 }];
var p: any[] = q;
var r: any[] = q;

function main() {
    print(p.length, r.length);
    print("done.");
}
