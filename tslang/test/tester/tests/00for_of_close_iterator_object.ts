// Leaving a for...of early closes a hand-written iterator too: its `return` is called, with no argument as JavaScript
// calls it (#1952). The value was passed: an arrow `return: () => ...` was "Expected 0 arguments, but got 1".
class Lines {
    closed = 0;
    [Symbol.iterator]() {
        let i = 0;
        const self = this;
        return {
            next: () => (i < 3 ? { value: "v" + i++, done: false } : { value: "", done: true }),
            return: () => {
                self.closed++;
                return { value: "", done: true };
            },
        };
    }
}

function firstTwo(l: Lines) {
    for (const x of l) {
        if (x === "v1") return x;
    }

    return "";
}

function main() {
    const l = new Lines();
    let seen = "";
    for (const x of l) {
        if (x === "v1") break;
        seen += x;
    }

    assert(seen == "v0" && l.closed == 1, "break closes it");

    assert(firstTwo(l) == "v1" && l.closed == 2, "return closes it");

    // run to the end: not closed
    for (const x of l) {
        seen += x;
    }

    assert(l.closed == 2, "finished, not closed");
    print("done.");
}
