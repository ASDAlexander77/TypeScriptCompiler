// The cause of an Error (#2113) and the errors of Promise.any (#2112), which -mm=own moves where it copied an `any` that holds
// an object: the program ended with nothing said
function wraps() {
    try {
        throw new TypeError("t");
    } catch (e) {
        throw new Error("wrap", { cause: e });
    }
}

async function run() {
    let caught = false;
    try {
        await Promise.any([Promise.reject(new TypeError("a")), Promise.reject("s")]);
    } catch (e) {
        caught = true;
        const g = e as AggregateError;
        assert(g.errors.length == 2, "each reason");
        assert((g.errors[0] as Error).message == "a", "an error among them");
    }
    assert(caught, "all rejected");
    print("done.");
}

function main() {
    let caught = false;
    try {
        wraps();
    } catch (e) {
        caught = true;
        assert((e as Error).message == "wrap", "the error thrown");
        assert(((e as Error).cause as Error).message == "t", "its cause");
    }
    assert(caught, "thrown");
    const cause = "why";
    const w = new RangeError("r", { cause });
    assert(w.cause == "why" && w.name == "RangeError", "a cause that is text");
}

main();
run();
