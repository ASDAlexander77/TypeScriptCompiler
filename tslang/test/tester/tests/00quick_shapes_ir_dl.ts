// The library's Math functions made instructions (#2448), and a string's character codes read as integers (#2444)
export function low(a: int, b: int): int { return Math.imul(a, b); }
export function zeros(a: int): int { return Math.clz32(a); }
export function whole(a: number): number { return Math.floor(a) + Math.ceil(a) + Math.trunc(a) + Math.round(a) + Math.abs(a) + Math.sqrt(a); }
export function tests(a: number): boolean { return Number.isInteger(a) || Number.isNaN(a) || isNaN(a) || !isFinite(a) || !Number.isFinite(a); }
export function hash(text: string): int {
    let h = 0;
    for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) & 0xffffff;
    return h;
}

export function countSpaces(text: string): number {
    let count = 0;
    for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) == 32) count++;
    return count;
}

assert(low(-1, 5) == -5 && zeros(1) == 31);
assert(whole(4) == 22 && tests(5) && !tests(5.5));
assert(hash("ab") == 3105);
assert(countSpaces("a b c d e f g h i j k l m n o p q r s t") == 19);
print("done.");
