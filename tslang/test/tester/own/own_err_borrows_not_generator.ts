// -mm=own rejects: `@borrows` on a function that returns neither a generator over its argument nor a value
// of its own that could read it.
class Word {
    constructor(public text: string) {}
}

@borrows("w")
export function lengthOf(w: Word) {
    return w.text.length;
}

function main() {
    const w = new Word("abc");
    print(lengthOf(w));
}
