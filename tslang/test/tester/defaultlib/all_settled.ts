// #1555: Promise.allSettled gives a result for a promise that is rejected; it threw while the array was made
async function f(x: number) {
    if (x == 2) throw "bad";
    return x * 10;
}

async function run(): Promise<number> {
    const r = await Promise.allSettled([f(1), f(2), f(3)]);
    assert(r.length == 3 && r[0].status == "fulfilled" && r[0].value == 10, "a fulfilled one");
    assert(r[1].status == "rejected" && r[1].value === undefined && r[2].value == 30, "a rejected one");
    assert(`${r[1].reason}` == "bad", "its reason");

    let kept = 0;
    for (const s of await Promise.allSettled([1, 2, 3].map(x => f(x)))) {
        if (s.status === "fulfilled") kept++;
    }

    assert(kept == 2, "of a map");
    const named = await Promise.allSettled([1, 2].map(f));
    assert(named[0].value == 10 && named[1].status == "rejected", "of a map of a function by name");
    const given = await Promise.allSettled([1, 2]);
    assert(given.length == 2 && given[1].value == 2, "values");
    return kept;
}

async function main() {
    await run();
    print("done.");
}
