// TSLANG 236: under -mm=own a call that overwrote any field of a type a borrow could have (`this.bag = order` of an
// `int[]`) ended every borrow its caller held of a call's result, even of an unrelated field: "a value that borrows
// the result of 'T.get' is used here after it may be released or overwritten". A result that borrows one argument
// now says the places it is read through (`this.lists[0]`), and only an overwrite of those ends it. Every model runs
// it; the allocations between the steps would show a block freed early.

@final class Holder {
    n = 0;
    bag: int[] = [];
    lists: int[][] = [[1, 2], [30]];
    tags: string[] = [];

    @lends("this") get(): int[] {
        return this.lists[0];
    }

    @lends("this") at(i: int): int[] {
        return this.lists[i];
    }

    work() {
        const order: int[] = [7];
        this.bag = order;
        this.tags.push("t" + this.n);
        this.n++;
    }

    run(): int {
        let s = 0;
        for (const i of this.get()) {
            this.work();
            const churn: int[] = [i, i, i];
            s += i + churn.length;
        }

        for (const i of this.at(1)) {
            this.work();
            const churn: int[] = [i, i];
            s += i + churn.length;
        }

        return s;
    }
}

function main() {
    const h = new Holder();
    const r = h.run();
    print(r, h.n, h.bag.length, h.tags.length);
    assert(r == 41 && h.n == 3 && h.bag.length == 1 && h.tags.length == 3);
    print("done.");
}
