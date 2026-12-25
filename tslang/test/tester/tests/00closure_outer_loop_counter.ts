// A closure made in an inner loop that reads the counter of an outer `for (let ...)` loop: under -mm=own every such
// closure would have owned the one cell of the outer iteration ("'r' is moved inside a loop", #2472). A counter the
// body does not assign is taken by value, which is what a closure sharing the cell would see.
function f(): number {
    let c: number = 0;
    for (let r = 0; r < 3; r++) {
        const fs: (() => number)[] = [];
        for (let i = 0; i < 4; i++) fs.push(() => i + r);
        for (let i = 0; i < fs.length; i++) c += fs[i]();
    }
    return c;
}

// the body assigns the counter: closures take the value of the iteration they are made in
function g(): number {
    let c: number = 0;
    const fs: (() => number)[] = [];
    for (let r = 0; r < 6; r++) {
        if (r == 2) r++;
        fs.push(() => r * 10);
    }
    for (let i = 0; i < fs.length; i++) c += fs[i]();
    return c;
}

// three loops deep, two counters of outer loops, a boolean and a number
function h(): number {
    let c: number = 0;
    for (let a = 0; a < 2; a++) {
        for (let b = 0.5; b < 2; b++) {
            const fs: (() => number)[] = [];
            for (let k = 0; k < 3; k++) fs.push(() => a * 100 + b * 10 + k);
            for (const fn of fs) c += fn();
        }
    }
    return c;
}

// the closures of one iteration called in a later one see their own iteration's counter
function later(): number {
    const all: (() => number)[] = [];
    for (let r = 1; r <= 3; r++) {
        for (let i = 0; i < 2; i++) all.push(() => r);
    }
    let c: number = 0;
    for (let i = 0; i < all.length; i++) c = c * 10 + all[i]();
    return c;
}

assert(f() == 30, "the outer counter read by the closures of an inner loop");
assert(g() == 130, "a counter the body assigns");
assert(h() == 732, "two outer counters, three loops deep");
assert(later() == 112233, "closures called after their iteration");
print("done.");
