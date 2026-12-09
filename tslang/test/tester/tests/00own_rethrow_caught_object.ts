// A caught object thrown again moves out of the catch variable: under -mm=own, `catch (x) { throw x; }` of an
// object stopped the program ("cannot copy an 'any' that holds an object"), the throw taking a copy of the variable
// it was emptying. Also an object thrown through an `await` (00await_throw_caught.ts), which is caught in the task
// and thrown again after the await the same way.
class Failure {
    constructor(public code: number, public text: string) {}
}

function fails(code: number): number { throw new Failure(code, "f" + code); }

function rethrows(code: number): number {
    try {
        return fails(code);
    } catch (x) {
        throw x;
    }
}

function rethrowsSome(code: number): number {
    try {
        return fails(code);
    } catch (x) {
        if (code > 5) {
            throw x;
        }

        return -code;
    }
}

async function failsLater(code: number): Promise<number> { throw new Failure(code, "later"); }

function main() {
    let code: number = 0;
    try { rethrows(3); } catch (e) { code = (<Failure>e).code; }
    assert(code == 3, "a caught object thrown again");

    let text = "";
    try {
        try { fails(4); } catch (x) { throw x; }
    } catch (e) {
        text = (<Failure>e).text;
    }
    assert(text == "f4", "thrown again from a nested try");

    assert(rethrowsSome(2) == -2, "kept on the way that does not throw it");
    code = 0;
    try { rethrowsSome(7); } catch (e) { code = (<Failure>e).code; }
    assert(code == 7, "thrown again on one way only");

    let sum: number = 0;
    for (let i = 1; i <= 5; i++) {
        try { rethrows(i); } catch (e) { sum += (<Failure>e).code; }
    }
    assert(sum == 15, "thrown again in a loop");

    code = 0;
    try { await failsLater(9); } catch (e) { code = (<Failure>e).code; }
    assert(code == 9, "an object thrown through an await");

    print("done.");
}
