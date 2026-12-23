// The loops string-length-ir.cmake looks at: a length found once.
export function readParam(s: string): number {
    let n: number = 0;
    for (let i = 0; i < s.length; i++) {
        if (s[i] == "a") n++;
    }

    return n;
}

export function readBuilt(count: int): number {
    let s = "";
    for (let i = 0; i < count; i++) s += "ab"[i & 1];
    let n: number = 0;
    for (let r = 0; r < 100; r++) {
        for (let i = 0; i < s.length; i++) {
            if (s[i] == "a") n++;
        }
    }

    return n;
}
