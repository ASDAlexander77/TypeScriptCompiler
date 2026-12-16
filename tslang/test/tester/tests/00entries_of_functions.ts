// Object.entries of an object of functions: each pair is a key and a function (#1609). Not under -mm=own, which can't say who
// owns the functions read out of the object
function main() {
    const ops = { inc: (x: number) => x + 1, twice: (x: number) => x * 2 };
    let text = "";
    for (const [k, f] of Object.entries(ops)) {
        text += k + f(3);
    }

    assert(text == "inc4twice6");
    print("done.");
}
