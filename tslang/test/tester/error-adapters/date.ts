// A program that makes a Date, held in an any, and throws: what error-adapters-numbers.cmake looks for has to be found
// in its executable.
function risky(when: any): number {
    if (<number>when > 1) {
        throw new Error("too late");
    }

    return 0;
}

try {
    console.log(risky(new Date(5)));
} catch (e) {
    console.log("caught");
}

console.log("ALL DONE");
