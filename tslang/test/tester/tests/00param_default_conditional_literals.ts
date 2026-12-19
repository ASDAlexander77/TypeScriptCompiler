// A parameter with no type written whose default is a conditional of two literals is of their type, as one literal's
// default makes it: any other value may be given for it (#1972). A negative literal in a type is printed signed.
function step(start: number, end: number, by = end > start ? 1 : -1) {
    return by;
}

function direction(up: boolean, name = up ? "up" : "down") {
    return name;
}

function main() {
    assert(step(0, 5) == 1 && step(5, 0) == -1 && step(0, 10, 3) == 3, "numbers");
    assert(direction(true) == "up" && direction(false) == "down" && direction(true, "left") == "left", "strings");
    print("done.");
}
