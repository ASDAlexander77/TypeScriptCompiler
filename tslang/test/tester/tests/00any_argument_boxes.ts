// The boxes of `any` arguments, and of an `any` result, once the callee is inlined (#2504): under own they were
// made and freed on each call. What the calls give is compared with what Node gives.

function sum(a: any, b: any): any { return a + b; }
function first(a: any, b: any): any { return a; }
function pick(a: any, b: any, c: boolean): any { return c ? a : b; }
function twice(a: any): any { return <number>a * 2; }
function text(a: any): string { return "" + a; }

export function callSum(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>sum(i, 2);
    return c;
}

export function callFirst(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>first(i, 0.5);
    return c;
}

export function callFirstText(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>first(i, "a");
    return c;
}

export function callTwice(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>twice(i);
    return c;
}

export function callPick(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>pick(i, 0.5, i % 3 != 0);
    return c;
}

export function callMixed(n: int): string {
    let s = "";
    for (let i: number = 0; i < n; i++) s += text(sum(i, i % 2 == 0 ? "x" : 1)) + " ";
    return s;
}

export function callKept(n: int): number {
    let kept: any = 0;
    for (let i: number = 0; i < n; i++) {
        const r = sum(i, 1);
        if (i % 4 == 0) kept = r;
    }
    return <number>kept;
}

export function callThrows(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) {
        try {
            const r = sum(i, 2);
            if (i == 3) throw r;
            c += <number>r;
        } catch (e: any) {
            c += 100;
        }
    }
    return c;
}

function results(): string {
    let out = "";
    out += callSum(10) + "|";
    out += callFirst(10) + "|";
    out += callPick(10) + "|";
    out += callMixed(5) + "|";
    out += callKept(10) + "|";
    out += callThrows(6) + "|";
    out += callSum(0) + "|";
    out += callFirstText(10) + "|";
    out += callTwice(10) + "|";
    return out;
}

function main() {
    const r = results();
    assert(r == "65|45|29|0x 2 2x 4 4x |9|122|0|45|90|", r);
    print("done.");
}
