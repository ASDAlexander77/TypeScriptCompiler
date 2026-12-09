// An exception out of an awaited expression is caught by a `try` around the `await`. The expression runs as a task
// of the async runtime (async.execute): what it threw used to end the task instead - the program stopped
// (std::terminate, or "awaited operand is in error state"), or with --opt the throw was lost and the code after the
// await ran. It is caught in the task and thrown again after the await.
class Failure {
    constructor(public code: number, public text: string) {}
}

async function failsWithNumber(): Promise<number> { throw 5; }
async function failsWithString() { throw "bad"; }
async function failsWithObject() { throw new Failure(7, "seven"); }
function failsSync(): number { throw new Failure(8, "eight"); }
async function twice(x: number) { return x * 2; }
async function label(s: string) { return s + "!"; }

// passes an exception from the task it awaits on to its own caller
async function forwards() {
    const v = await failsWithNumber();
    return v + 1;
}

// awaits inside the awaited expression, and catches one of its own
async function nested() {
    let inner = 0;
    try { await failsWithString(); } catch (e) { inner = 1; }
    const v = await twice(await twice(3));
    return v + inner;
}

async function run() {
    let n: number = 0;
    try { await failsWithNumber(); n = -1; } catch (e) { n = <number>e; }
    assert(n == 5, "a number thrown by an awaited async function");

    let s = "";
    try { await failsWithString(); s = "no"; } catch (e) { s = <string>e; }
    assert(s == "bad", "a string thrown by an awaited async function");

    let code: number = 0;
    let text = "";
    try { await failsWithObject(); } catch (e) {
        const f = <Failure>e;
        code = f.code;
        text = f.text;
    }
    assert(code == 7 && text == "seven", "an object thrown by an awaited async function");

    code = 0;
    try { const v = await failsSync(); code = v; } catch (e) { code = (<Failure>e).code; }
    assert(code == 8, "a throw out of a plain function awaited");

    let fwd: number = 0;
    try { fwd = await forwards(); } catch (e) { fwd = 100 + <number>e; }
    assert(fwd == 105, "an exception passed on by an async function to its caller");

    assert(await nested() == 13, "awaits inside the awaited expression, one throwing and caught there");

    let order = "";
    try {
        try { await failsWithString(); } finally { order += "f"; }
    } catch (e) { order += "c"; }
    assert(order == "fc", "a finally runs before the outer catch");

    // nothing thrown: the values come through as before
    assert(await twice(21) == 42, "a number awaited");
    assert(await label("ok") == "ok!", "a string awaited");

    // in a loop, every other one throwing
    let sum: number = 0;
    let thrown = 0;
    for (let i = 0; i < 10; i++) {
        try {
            sum += i % 2 == 0 ? await twice(i) : await failsWithNumber();
        } catch (e) {
            thrown++;
        }
    }
    assert(sum == 40 && thrown == 5, "awaits in a loop");

    let collected = "";
    for await (const x of awaitsBetweenYields()) {
        collected += x;
    }
    assert(collected == "ab!c", "an async generator awaiting between its yields");

    // a string result beside a typed catch
    let result = "";
    try {
        result = await label("x" + sum);
    } catch (e: Failure) {
        result = "no";
    }
    assert(result == "x40!", "a string result beside a typed catch");
}

async function* awaitsBetweenYields() {
    yield "a";
    yield await label("b");
    let inner = "";
    try { await failsWithString(); } catch (e) { inner = "c"; }
    yield inner;
}

function main() {
    run();

    let caught = false;
    try { await failsWithNumber(); } catch (e) { caught = true; }
    assert(caught, "an await in a plain function");

    print("done.");
}
