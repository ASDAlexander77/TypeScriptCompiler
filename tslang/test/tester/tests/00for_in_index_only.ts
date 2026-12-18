// #1848: a for...in key read only as the index of the array it walks is the index itself - no string is made for it
// and parsed back (strtoll), as the IR test test-for-in-index-key-no-string checks
function sum(a: number[]) {
    let total: number = 0;
    for (let i in a) total += a[i];
    return total;
}

function main() {
    const t = sum([1, 2, 3]);
    assert(t == 6, "sum");
    print("done.");
}
