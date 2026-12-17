// #1763: a variable with no type written, given a choice of literals, is of the type they are of (`let x = 1.25` is a
// number, so is `let x = b ? 1.25 : 2.1`): it was the union of the literals, and another value was refused.
// One of a literal type that is written keeps it.
type Rate = 1.25 | 2.1;
type Side = "left" | "right";

let moduleRate = pick(true) ? 1.25 : 2.1;
const moduleChoice = pick(false) ? 3 : 4.5;
let moduleCopy = moduleChoice;
let moduleText = pick(false) ? "a" : "b";

function pick(b: boolean) { return b; }

function numbers(b: boolean, k: int) {
    let x = b ? 1.25 : 2.1;
    x += 0.5;
    assert(x == 1.75);

    var v = b ? 1.25 : 2.1;
    v = v * 2;
    assert(v == 2.5);

    let i = b ? 0 : 4;
    i = i | k;
    assert(i == 2);

    let negative = b ? -1 : 1;
    negative = negative * k;
    assert(negative == -2);

    let nested = b ? (k > 1 ? 0.5 : 1.5) : 2.5;
    nested = nested + 7;
    assert(nested == 7.5);

    let mixed = b ? 1 : 2.5;
    mixed += 0.25;
    assert(mixed == 1.25);
}

function fromConst(b: boolean) {
    const y = b ? 1.25 : 2.1;
    let x = y;
    x += 0.5;
    assert(x == 1.75);
    assert(y == 1.25);

    const z = y;
    let w = z;
    w = 9.5;
    assert(w == 9.5);
}

function strings(b: boolean) {
    let s = b ? "a" : "b";
    s = "c";
    assert(s == "c");
    s += "d";
    assert(s == "cd");
}

function captured(b: boolean) {
    let total = b ? 0.5 : 1.5;
    const add = (n: number) => { total += n; };
    add(1.25);
    add(1.25);
    assert(total == 3);
}

function inLoop() {
    let widest = pick(false) ? 0.25 : 0.75;
    for (let i = 0; i < 4; i++) {
        let step = i > 1 ? 1.5 : 0.5;
        step *= 2;
        widest = step > widest ? step : widest;
    }

    assert(widest == 3);
}

// a written type is a restriction, and the values it names are taken
function written(b: boolean) {
    let r: Rate = b ? 1.25 : 2.1;
    r = 2.1;
    assert(r == 2.1);

    let z: 0 | 4 = 0;
    z = 4;
    assert(z == 4);

    const y: Side = b ? "left" : "right";
    let side = y;
    side = "right";
    assert(side == "right");
    const back: Side = side;
    assert(back == "right");

    let n: 1 | 2 | null = null;
    n = 2;
    assert(n == 2);
}

function main() {
    numbers(true, 2);
    fromConst(true);
    strings(true);
    captured(true);
    inLoop();
    written(true);

    moduleRate += 1;
    assert(moduleRate == 2.25);
    moduleText = "other";
    assert(moduleText == "other");
    moduleCopy += 1;
    assert(moduleCopy == 5.5);
    assert(moduleChoice == 4.5);
    print("done.");
}
