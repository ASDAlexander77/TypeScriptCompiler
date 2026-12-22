// a closure's captured local used after a call of a callback parameter inside it: no call it makes writes its own box
// (-mm=own: 20803, "'seen' borrows a field but is used here after it may be released", #2077)
function uniqBy(xs: string[], key: (x: string) => string): string[] {
    const seen = new Set<string>();
    return xs.filter(x => {
        const k = key(x);
        if (seen.has(k)) return false;
        seen.add(k);
        return true;
    });
}

function countBy(xs: number[], key: (x: number) => number) {
    const counts: number[] = [0, 0, 0];
    xs.forEach(x => {
        const k = key(x);
        counts[k] = counts[k] + 1;
    });
    return counts;
}

function main() {
    assert(uniqBy(["ab", "ac", "b"], s => s[0]).join() == "ab,b", "uniqBy");
    assert(countBy([1, 2, 3, 4, 5], x => x % 3).join() == "1,2,2", "countBy");
    print("done.");
}
