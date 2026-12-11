// -mm=own: in a program's entry module an exported constructor is closed (USER RULING 2026-12-10): no
// other module calls it, so storing its parameter needs no @keeps. Built as a library (--emit=llvm,
// test-own-library-export-kept) the same source is still the error.
export class Tag { constructor(public name: string) {} }

export class Holder {
    tag: Tag;
    constructor(tag: Tag) {
        this.tag = tag;
    }
}

function main() {
    const h = new Holder(new Tag("a"));
    print(h.tag.name);
}
