// Promise.any of promises that are all rejected rejects with an AggregateError of their reasons, in order (#1942): it
// was an Error, with no `errors`. (Not -mm=own, which reads no `any` by its keys.)
async function bad(m: string): Promise<number> {
    throw new Error(m);
}

async function good(n: number): Promise<number> {
    return n;
}

async function main() {
    // (what the catch saw, asserted after it: an assert in it does not compile ahead of time on Windows, #1963)
    let seen = "";
    try {
        await Promise.any([bad("x"), bad("y")]);
    } catch (e: any) {
        seen = (e instanceof AggregateError) + "|" + e.message + "|" + e.errors.length + "|" + e.errors[0].message + e.errors[1].message;
    }

    assert(seen == "true|All promises were rejected|2|xy", "an AggregateError of the reasons, in order");

    assert((await Promise.any([bad("x"), good(4), good(5)])) == 4, "the first fulfilled");
    print("done.");
}
