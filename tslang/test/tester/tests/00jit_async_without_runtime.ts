// async/await under the JIT with no --shared-libs: under rc and own nothing in the process gave the async runtime
// ("Symbols not found: mlirAsyncRuntimeExecute", #2071)
async function twice(v: number) { return v * 2; }
async function run() {
    const x = await twice(2);
    assert(x == 4, "awaited");
    print("ALL DONE");
}
function main() { run(); }
