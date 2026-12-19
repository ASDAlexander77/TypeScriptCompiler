// An untyped callback written in a generic function that names its type parameters (`as [A, B]`): they are as the
// function was given them (#1959). Its result was any[], and `[s, n]` of it could not be taken apart.
function zip<A, B>(a: A[], b: B[]) {
    return a.map((x, i) => [x, b[i]] as [A, B]);
}

function pairUp<A>(a: A[]) {
    return a.map((x) => [x, x] as [A, A]);
}

function firsts<T>(xs: T[][]) {
    return xs.map((x) => x[0] as T).filter((v) => v !== undefined);
}

function main() {
    assert(zip(["a", "b"], [1, 2]).map(([s, n]) => s + n).join() == "a1,b2", "zip");
    const z = pairUp([1, 2]);
    assert(z.length == 2 && z[1][0] + z[1][1] == 4, "pairUp");
    assert(firsts([[3, 4], [5]]).join() == "3,5", "firsts");
    print("done.");
}
