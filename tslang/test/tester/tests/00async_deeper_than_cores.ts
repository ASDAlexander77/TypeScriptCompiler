// Async functions that wait for each other, more of them than the computer has cores (#2724)
let failed = 0;
let made = 0;

async function itself(n: number): Promise<number> { made++; return n ? await itself(n - 1) + 1 : 0; }

async function eachOther(n: number) {
    const pa = async (x: number): Promise<number> => { made++; return x ? await pb(x - 1) + 1 : 0; };
    const pb = async (x: number): Promise<number> => { made++; return x ? await pa(x - 1) + 1 : 0; };
    return await pa(n);
}

async function twice(n: number): Promise<number> {
    if (n == 0) return 1;
    return await twice(n - 1) + await twice(n - 1);
}

async function throwsAt(n: number): Promise<number> {
    if (n == 0) throw 7;
    return await throwsAt(n - 1) + 1;
}

async function run() {
    if (await itself(300) != 300) failed++;
    if (await eachOther(300) != 300) failed++;
    if (made != 602) failed++;
    // the workers of the calls before are used again
    for (let i = 0; i < 20; i++) if (await itself(50) != 50) failed++;
    if (await twice(7) != 128) failed++;
    let caught = 0;
    try { await throwsAt(100); } catch (e) { caught = 1; }
    if (caught != 1) failed++;
}

function main() {
    run();
    if (failed) print("failed", failed, made);
    assert(failed == 0);
    print("done.");
}
