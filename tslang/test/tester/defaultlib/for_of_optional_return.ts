// not -mm=own: an iterator is not closed early there (its return() is limited)
// A for...of left early over an Iterator<T> calls its return() where it has one (#1952), and an iterator without one is
// left as it is: the loop's close is `return?.()`. A plain call of an optional method calls what is there (#2023), so
// the close made as a plain call threw "a function that is not there is called" for an iterator without return()
class Plain implements Iterable<number> {
    [Symbol.iterator](): Iterator<number> {
        let i = 0;
        return {
            next: () => {
                i++;
                return { value: i, done: i > 3 };
            },
        };
    }
}

class Closing implements Iterable<number> {
    closed = 0;
    [Symbol.iterator](): Iterator<number> {
        let i = 0;
        const self = this;
        return {
            next: () => {
                i++;
                return { value: i, done: i > 3 };
            },
            return: () => {
                self.closed++;
                return { value: 0, done: true };
            },
        };
    }
}

function main() {
    let sum = 0;
    for (const x of new Plain()) {
        if (x == 3) break;
        sum += x;
    }

    assert(sum == 3, "an iterator without return()");
    const c = new Closing();
    for (const x of c) {
        if (x == 2) break;
    }

    assert(c.closed == 1, "an iterator with return()");
    print("done.");
}
