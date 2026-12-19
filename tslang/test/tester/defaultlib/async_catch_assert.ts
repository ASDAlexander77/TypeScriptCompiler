// An assert in the catch of an async function, after an `await` in the try, compiled ahead of time on Windows (#1963):
// the assert's failure block, which MLIR shares between asserts and the throws' continuations, was given the catch's
// funclet bundle where the catch's pad does not dominate it ("input module cannot be verified").
async function f(m: string): Promise<number> {
    throw new Error(m);
}

async function main() {
    let n = 0;
    try {
        await f("x");
    } catch (e) {
        assert((<Error>e).message == "x", "the first reason");
        n++;
    }

    try {
        await f("y");
    } catch (e) {
        assert((<Error>e).message == "y", "the second reason");
        n++;
    }

    assert(n == 2, "both caught");
    print("done.");
}
