// Async functions of a block that name each other, in a function and in the module's code (#2687)
let failed = 0;

async function inFunction() {
    let c = 0;
    const pa = async (x: number): Promise<number> => { c++; return x ? await pb(x - 1) : c; };
    const pb = async (x: number): Promise<number> => { c += 10; return x ? await pa(x - 1) : c; };
    return await pa(3);
}

let moduleResult = 0;
{
    let c = 0;
    const pa = async (x: number): Promise<number> => { c++; return x ? await pb(x - 1) : c; };
    async function pb(x: number): Promise<number> { c += 100; return x ? await pa(x - 1) : c; }
    const done = async () => { moduleResult = await pa(2); };
    done();
}

async function run() {
    if (await inFunction() != 22) failed++;
    if (moduleResult != 102) failed++;
}

function main() {
    run();
    if (failed) print("failed", failed, moduleResult);
    assert(failed == 0);
    print("done.");
}
