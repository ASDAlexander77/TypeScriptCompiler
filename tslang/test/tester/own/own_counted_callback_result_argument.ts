// Refused before #2978: what a call hands back of what it was given is now counted where neither a move nor a borrow is
// proven (own warns), and the output is what gc prints. What it was written for:
// TSLANG_ISSUES 33: a result stored in a field must be the caller's; this callback gives back its
// argument.
class Box {
    constructor(public value: int) {}
}

class Apply<R> {
    result: R;

    constructor(public fn: (x: R) => R) {}

    run(x: R) {
        this.result = this.fn(x);
    }
}

function same(x: Box): Box {
    return x;
}

function main() {
    const box = new Box(1);
    const apply = new Apply<Box>(same);
    apply.run(box);
    print(apply.result.value + box.value);
}
