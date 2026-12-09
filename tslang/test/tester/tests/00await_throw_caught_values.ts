// An exception out of an awaited expression is caught by a `try` around the `await` (00await_throw_caught.ts), in
// every memory model, -mm=own included: a number or a string thrown, an owned result kept. (Under -mm=own an object
// thrown through an await stops as `catch (x) { throw x; }` does: the `any` that carries it can't be copied.)
async function failsWithNumber(): Promise<number> { throw 5; }
async function failsWithString() { throw "bad" + 1; }
async function label(s: string) { return s + "!"; }

async function* awaitsBetweenYields() {
    yield "a";
    yield await label("b");
    let inner = "";
    try { await failsWithString(); } catch (e) { inner = "c"; }
    yield inner;
}

async function run() {
    let n: number = 0;
    try { await failsWithNumber(); n = -1; } catch (e) { n = <number>e; }
    assert(n == 5, "a number thrown by an awaited async function");

    let s = "";
    try { await failsWithString(); s = "no"; } catch (e) { s = <string>e; }
    assert(s == "bad1", "a string thrown by an awaited async function");

    let thrown = 0;
    let text = "";
    for (let i = 0; i < 10; i++) {
        try {
            if (i % 2 == 0) {
                text = await label("v" + i);
            } else {
                await failsWithNumber();
            }
        } catch (e) {
            thrown++;
        }
    }
    assert(thrown == 5 && text == "v8!", "awaits in a loop, an owned string result kept");

    let collected = "";
    for await (const x of awaitsBetweenYields()) {
        collected += x;
    }
    assert(collected == "ab!c", "an async generator awaiting between its yields");
}

function main() {
    run();
    print("done.");
}
