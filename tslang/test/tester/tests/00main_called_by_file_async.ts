// an async main called by the file's top-level code runs once (#1215)
let runs = 0;

export async function main() {
    await 0;
    assert(runs == 0, "main runs once");
    runs++;
    print("done.");
}

await main();
assert(runs == 1, "awaited main ran");
