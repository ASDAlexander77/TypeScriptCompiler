// -mm=own: three shapes own refused although nothing in them is shared

// the rest of a string array destructured (`const [w0, ...ws] = words`): the rest is filled element by element, and
// each element written into it looked like an overwrite of `words[]`, which `w0` borrows
function restOfStrings(i: number) {
    const words: string[] = ["a" + i, "b", "c"];
    const [w0, ...ws] = words;
    ws.push("d");
    return w0 + ws.length;
}

// a literal with a spread in it, an element of another literal (`[[...xs]]`): read out of the slot it was filled in, it
// took "a second reference"
function nestedSpread(i: number) {
    const xs = [1, 2, i];
    const d: number[][] = [[...xs]];
    const e = [[...xs], [...xs]];
    return d[0].length + e[1][2];
}

// a getter's string used after another getter is called (`this.name + " " + this.sides`): the call may free what the
// first getter lends, so the string is copied (as a `let` holding it is, USER RULING 11-27)
abstract class Shape {
    abstract name: string;
    abstract readonly sides: number;
    describe() { return this.name + " " + this.sides; }
}

class Square extends Shape {
    private n = "square";
    get name() { return this.n; }
    set name(v: string) { this.n = v; }
    get sides() { return 4; }
}

function main() {
    for (let i = 0; i < 3; i++) {
        assert(restOfStrings(i) == "a" + i + "3", "rest of strings");
        assert(nestedSpread(i) == 3 + i, "nested spread");
        const s = new Square();
        s.name = "sq" + i;
        assert(s.describe() == "sq" + i + " 4", "getter after getter");
    }

    print("done.");
}
