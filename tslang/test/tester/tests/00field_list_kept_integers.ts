// A class field that is a list of whole numbers, read and written by whole numbers only, stays one of integers; one that a `number`
// is written into, or that is given as a list, is a `number[]` (#2885). Each field has a name of its own: the file's uses go by it.

class Table {
    next = [2, 0, 1];
    grid = [[1, 2], [3, 4]];
    private seen = [0, 0, 0];

    at(i: number) {
        this.seen[i]++;
        return this.next[this.next[i]];
    }

    bump(i: number, j: number) {
        this.grid[i][j] += 5;
        return this.grid[i][j];
    }

    visits() {
        let sum = 0;
        for (const v of this.seen) sum += v;
        return sum / 4;
    }
}

function half() {
    return 0.5;
}

class Written {
    byParameter = [0, 0];
    byList = [0, 0];
    byCall = [0, 0];
    byVariable = [0, 0];
    byField = [[0, 0], [0, 0]];
    byLiteral = [4, 2];
    byDivision = [4, 2];
    byRow = [[1, 2], [3, 4]];
    byLoop = [[1, 2], [3, 4]];
    weight: number = 2.5;

    put(value: number, values: number[]) {
        this.byParameter[1] = value;
        for (let i = 0; i < 2; i++) this.byList[i] += values[i] * 2;
        this.byCall[0] = -half();
        const more = half() + 1;
        this.byVariable[1] = more > 1 ? more : 2;
        this.byField[1][0] = this.weight;
        this.byLiteral[0] *= 0.5;
        this.byLiteral[1] = 1e-1;
        this.byDivision[0] /= 8;
        this.byDivision[1] = 1 / 4;
        const row = this.byRow[1];
        row[0] = 1.5;
        for (const each of this.byLoop) each[0] = 2.5;
    }
}

class Base {
    steps = [1, 2];

    step(i: number) {
        return this.steps[i];
    }
}

class Derived extends Base {
    steps = [3, 4];
}

const table = new Table();
assert(table.at(0) == 1 && table.at(1) == 2 && table.next.length == 3, "a table of indexes");
assert(table.bump(1, 0) == 8 && table.grid[1][0] / 16 == 0.5, "a table of rows");
assert(table.visits() == 0.5, "a sum of a private list");

const written = new Written();
written.put(1.5, [0.25, 1]);
assert(written.byParameter[1] == 1.5, "a parameter");
assert(written.byList[0] == 0.5 && written.byList[1] == 2, "an element of a list");
assert(written.byCall[0] == -0.5, "a call");
assert(written.byVariable[1] == 1.5, "a variable");
assert(written.byField[1][0] == 2.5, "a field");
assert(written.byLiteral[0] == 2 && written.byLiteral[1] == 0.1, "a literal");
assert(written.byDivision[0] == 0.5 && written.byDivision[1] == 0.25, "a division");
assert(written.byRow[1][0] == 1.5, "a row");
assert(written.byLoop[1][0] == 2.5, "a loop's row");

const derived = new Derived();
derived.steps[0] = 0.5;
assert(derived.step(0) == 0.5, "a base class's list");

print("done.");
