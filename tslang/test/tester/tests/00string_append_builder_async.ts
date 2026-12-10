// String append builder in an async function: appends before and after an `await` (the spec: async functions are
// builder sites; their continuation is a function of its own).

async function asyncAppend() {
    let s = "";
    s += "a";
    await 1;
    for (let i = 0; i < 3; i++) s += "b";
    return s;
}

async function main() {
    const v = await asyncAppend();
    assert(v == "abbb", "asyncAppend");
    print("done.");
}
