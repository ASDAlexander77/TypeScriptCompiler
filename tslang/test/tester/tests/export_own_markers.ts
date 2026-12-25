// The library side of @keeps, @borrows and @lends across a module boundary: the importer reads them from
// the declarations (__decls) and calls these knowing them. See import_own_markers.ts.
export class Tag {
    constructor(public name: string) {}
}

@final
export class Holder {
    tag: Tag;

    @keeps("tag")
    constructor(tag: Tag) {
        this.tag = tag;
    }

    @lends("this")
    peek(): Tag {
        return this.tag;
    }
}

@lends("h")
export function tagOf(h: Holder): Tag {
    return h.tag;
}

@final
export class Word {
    constructor(public text: string) {}

    @borrows("this")
    *letters() {
        for (const c of this.text) yield <string>c;
    }
}

@borrows("w")
export function *lettersOf(w: Word) {
    for (const c of w.text) yield <string>c;
}

// an object that reads its argument by an address it does not own (#2476): the importer owns the view, which may
// not outlive the text
export class View {
    constructor(private at: Opaque, public length: int) {}

    get text(): string {
        return <string>this.at + "";
    }
}

@borrows("s")
export function viewOf(s: string): View {
    return new View(<Opaque>s, s.length);
}
