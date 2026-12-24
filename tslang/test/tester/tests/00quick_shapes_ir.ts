// What the optimized code of these must hold, or must not (quick-shapes-ir.cmake): #2443, #2446, #2451

// a word told from others: its length and a word or two of memory, no call
export function rank(word: string): number {
    switch (word) {
        case "one": return 1;
        case "three": return 3;
        case "seven": return 7;
        case "thirteen": return 13;
    }
    return 0;
}

// a short piece put at the end
export function appendShort(n: int): string {
    let text = "";
    for (let i = 0; i < n; i++) text += "ab";
    return text;
}

// boxes nothing keeps, two at a time
function add(a: any, b: any): number { return <number>a + <number>b; }
export function sumBoxes(n: int): number {
    let total: number = 0;
    for (let i = 0; i < n; i++) total = add(total, i);
    return total;
}

assert(rank("seven") + rank("two") == 7);
assert(appendShort(3) == "ababab");
assert(sumBoxes(4) == 6);
print("done.");
