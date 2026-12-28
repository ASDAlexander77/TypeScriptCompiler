// what a `case { ... }` declares is no name of the next case (#2615)
function f(part: number): number {
    switch (part) {
        case 1: { const w = 100.5; return w; }
        case 2: return w;
    }
    return 0;
}
print(f(1), f(2));
