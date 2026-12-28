// An error thrown and caught, and nothing read of it through any: the program needs none of what reads one by key.
function risky(n: number): number {
    if (n > 1) {
        throw new Error("too big");
    }

    return n;
}

try {
    console.log(risky(1));
    console.log(risky(2));
} catch (e) {
    console.log("caught");
}

console.log("ALL DONE");
