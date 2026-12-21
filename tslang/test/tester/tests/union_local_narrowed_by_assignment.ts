// a union local given one of its members is that member from here on, as TypeScript narrows it:
// `x = "five"; x.length` read a number's length (#2073)
function never() { return false; }

function main() {
    let x: number | string = 5;
    x = "five";
    assert(typeof x == "string", "string after assignment");
    assert(x.length == 4, "string length");

    let y: number | string = "s";
    const c = never();
    if (c) y = 3;
    assert(typeof y == "string", "assigned in a branch not taken");

    let z: number | string = "q";
    let sum = 0;
    for (let i = 0; i < 2; i++) {
        z = i;
        sum += z + 1;
    }
    assert(sum == 3, "an integer given is the union's number");
    assert(typeof z == "number", "number after the loop");

    print("done.");
}
