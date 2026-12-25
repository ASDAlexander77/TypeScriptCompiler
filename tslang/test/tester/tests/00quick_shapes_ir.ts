// What the optimized code of these must hold, or must not (quick-shapes-ir.cmake): #2443, #2446, #2451, #2445, #2447,
// #2449, #2452, #2453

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

// words of two characters, the `kind` of many a union: one switch over the first byte, no length read (#2467)
export function figure(kind: string): number {
    switch (kind) {
        case "sq": return 1;
        case "re": return 2;
        case "sx": return 3;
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

// a remainder of whole numbers, and of a number that may be one
export function seventh(i: int): number { const x: number = i; return x % 7; }
// (a number less than the divisor is told without a division, #2464)
export function tenth(x: number): number { return x % 10; }

// a character compared as a string
export function isD(text: string, i: int): boolean { return text[i] == "d"; }

// an object made in each pass of a loop from the one before
class Vec {
    x: number; y: number;
    constructor(x: number, y: number) { this.x = x; this.y = y; }
    add(o: Vec): Vec { return new Vec(this.x + o.x, this.y + o.y); }
}
export function chain(n: int, step: number): number {
    let a = new Vec(0, 0);
    const b = new Vec(1, step);
    for (let i = 0; i < n; i++) a = a.add(b);
    return a.x * a.y;
}

// a function that changes a variable of the one around it
function each(list: number[], f: (x: number) => void) { for (let i = 0; i < list.length; i++) f(list[i]); }
const numbers: number[] = [1, 2, 3];
export function summed(): number { let t: number = 0; each(numbers, x => { t += x; }); return t; }

// an object's class
class Shape { n = 1; }
class Square extends Shape { side = 2; }
class Round extends Shape { r = 3; }
export function isSquare(s: Shape): boolean { return s instanceof Square; }

// the elements of an array of numbers
export function three(a: number, b: number): number[] { return [a, b, a + b]; }
export function none(): number[] { return []; }

assert(seventh(-9) == -2 && tenth(23.5) == 3.5);
assert(isD("abcd", 3) && !isD("abcd", 0));
assert(chain(4, 2) == 32);
assert(summed() == 6);
assert(isSquare(new Square()) && !isSquare(new Round()) && !isSquare(new Shape()));
assert(three(1, 2)[2] == 3 && none().length == 0);
assert(rank("seven") + rank("two") == 7);
assert(figure("sq") == 1 && figure("re") == 2 && figure("sx") == 3 && figure("s") == 0 && figure("sqr") == 0 && figure("") == 0);
assert(appendShort(3) == "ababab");
assert(sumBoxes(4) == 6);
print("done.");
