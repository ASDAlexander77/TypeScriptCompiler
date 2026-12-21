// `a().then(f)` of `async function a(): Promise<any>`: a promise is its value here, an `any`, and `then` of it was looked
// up among the keys of what it holds ("the value of type any called is not a function", #2032). The default library's
// `then`, as for a promise of a known type.
async function a(): Promise<any> {
    return 1;
}

async function b(): Promise<any> {
    return "two";
}

function main() {
    let got: any = 0;
    a().then((v) => { got = v; });
    assert(got == 1, "then of a Promise<any>");
    b().then((v) => { got = v; }).finally(() => { got = got + "!"; });
    assert(got == "two!", "then and finally");
    a().then(print);
    print("done.");
}
