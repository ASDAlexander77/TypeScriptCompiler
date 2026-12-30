// Functions that each call the one before twice: the inliner copied every function into its callers without a limit, which
// doubled the code at each level (#2792). 24 levels of it did not finish compiling.
function level0(k: number): number {
    let s: number = 0;
    for (let i = 0; i < 3; i++) if (i > k) s += i * k + 1;
    return s + k;
}

function level1(k: number): number { return k > 0 ? level0(k - 1) + level0(-1) : level0(k) - level0(1); }
function level2(k: number): number { return k > 1 ? level1(k - 1) + level1(-1) : level1(k) - level0(2); }
function level3(k: number): number { return k > 2 ? level2(k - 1) + level2(-1) : level2(k) - level0(3); }
function level4(k: number): number { return k > 3 ? level3(k - 1) + level3(-1) : level3(k) - level0(4); }
function level5(k: number): number { return k > 4 ? level4(k - 1) + level4(-1) : level4(k) - level0(5); }
function level6(k: number): number { return k > 5 ? level5(k - 1) + level5(-1) : level5(k) - level0(6); }
function level7(k: number): number { return k > 6 ? level6(k - 1) + level6(-1) : level6(k) - level0(7); }
function level8(k: number): number { return k > 7 ? level7(k - 1) + level7(-1) : level7(k) - level0(8); }
function level9(k: number): number { return k > 8 ? level8(k - 1) + level8(-1) : level8(k) - level0(9); }
function level10(k: number): number { return k > 9 ? level9(k - 1) + level9(-1) : level9(k) - level0(10); }
function level11(k: number): number { return k > 10 ? level10(k - 1) + level10(-1) : level10(k) - level0(11); }
function level12(k: number): number { return k > 11 ? level11(k - 1) + level11(-1) : level11(k) - level0(12); }
function level13(k: number): number { return k > 12 ? level12(k - 1) + level12(-1) : level12(k) - level0(13); }
function level14(k: number): number { return k > 13 ? level13(k - 1) + level13(-1) : level13(k) - level0(14); }
function level15(k: number): number { return k > 14 ? level14(k - 1) + level14(-1) : level14(k) - level0(15); }
function level16(k: number): number { return k > 15 ? level15(k - 1) + level15(-1) : level15(k) - level0(16); }
function level17(k: number): number { return k > 16 ? level16(k - 1) + level16(-1) : level16(k) - level0(17); }
function level18(k: number): number { return k > 17 ? level17(k - 1) + level17(-1) : level17(k) - level0(18); }
function level19(k: number): number { return k > 18 ? level18(k - 1) + level18(-1) : level18(k) - level0(19); }
function level20(k: number): number { return k > 19 ? level19(k - 1) + level19(-1) : level19(k) - level0(20); }
function level21(k: number): number { return k > 20 ? level20(k - 1) + level20(-1) : level20(k) - level0(21); }
function level22(k: number): number { return k > 21 ? level21(k - 1) + level21(-1) : level21(k) - level0(22); }
function level23(k: number): number { return k > 22 ? level22(k - 1) + level22(-1) : level22(k) - level0(23); }
function level24(k: number): number { return k > 23 ? level23(k - 1) + level23(-1) : level23(k) - level0(24); }

// (as Node gives)
assert(level24(2.5) == -306, "a fraction");
assert(level24(-1) == -304, "below zero");
print("done.");
