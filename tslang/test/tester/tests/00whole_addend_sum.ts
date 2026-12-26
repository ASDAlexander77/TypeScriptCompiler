// `s = (s + a[i]) | 0` over a number[] (#2516): the sum comes round the loop as an integer; an element that is a
// whole number of an s32 is added as one, any other takes the sum of doubles it took before (WholeAddendPass).
// quick-shapes-ir.cmake reads the IR; main holds every form against what Node gives, for whole numbers, sums that
// wrap, fractions, NaN, infinities and numbers past an s32.

export function orZero(a: number[]): number {
    let s: number = 0;
    for (let i = 0; i < a.length; i++) s = (s + a[i]) | 0;
    return s;
}

// (an int by its first value: the same sum)
export function intSum(a: number[]): number {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i];
    return s;
}

export function orZeroFrom(a: number[], from: number): number {
    let s: number = from | 0;
    for (let i = 0; i < a.length; i++) s = (s + a[i]) | 0;
    return s;
}

export function orZeroLess(a: number[]): number {
    let s: number = 0;
    for (let i = 0; i < a.length; i++) s = (s - a[i]) | 0;
    return s;
}

export function lessOrZero(a: number[]): number {
    let s: number = 7;
    for (let i = 0; i < a.length; i++) s = (a[i] - s) | 0;
    return s;
}

// the sum read on the way, too
export function orZeroHigh(a: number[]): number {
    let s: number = 0;
    let high: number = -1;
    for (let i = 0; i < a.length; i++) {
        s = (s + a[i]) | 0;
        if (s > high) high = s;
    }

    return s * 3 + high;
}

// whole numbers, every `step`th one with a half more (0: none)
function mixed(n: int, step: int): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(((i * 7919) % 100003) - 50000 + (step > 0 && i % step == 0 ? 0.5 : 0));
    return a;
}

function main() {
    {
        const a: number[] = [1, 2, 3, 40, -7, 1000000, -3];
        assert(orZero(a) == 1000036, "orZero(a): whole");
        assert(intSum(a) == 1000036, "intSum(a): whole");
        assert(orZeroFrom(a, 100) == 1000136, "orZeroFrom(a, 100): whole");
        assert(orZeroFrom(a, -2147483648) == -2146483612, "orZeroFrom(a, -2147483648): whole");
        assert(orZeroFrom(a, 3.75) == 1000039, "orZeroFrom(a, 3.75): whole");
        assert(orZeroLess(a) == -1000036, "orZeroLess(a): whole");
        assert(lessOrZero(a) == -1000055, "lessOrZero(a): whole");
        assert(orZeroHigh(a) == 4000147, "orZeroHigh(a): whole");
    }

    {
        const a: number[] = [];
        assert(orZero(a) == 0, "orZero(a): none");
        assert(intSum(a) == 0, "intSum(a): none");
        assert(orZeroFrom(a, 100) == 100, "orZeroFrom(a, 100): none");
        assert(orZeroFrom(a, -2147483648) == -2147483648, "orZeroFrom(a, -2147483648): none");
        assert(orZeroFrom(a, 3.75) == 3, "orZeroFrom(a, 3.75): none");
        assert(orZeroLess(a) == 0, "orZeroLess(a): none");
        assert(lessOrZero(a) == 7, "lessOrZero(a): none");
        assert(orZeroHigh(a) == -1, "orZeroHigh(a): none");
    }

    {
        const a: number[] = [5];
        assert(orZero(a) == 5, "orZero(a): one");
        assert(intSum(a) == 5, "intSum(a): one");
        assert(orZeroFrom(a, 100) == 105, "orZeroFrom(a, 100): one");
        assert(orZeroFrom(a, -2147483648) == -2147483643, "orZeroFrom(a, -2147483648): one");
        assert(orZeroFrom(a, 3.75) == 8, "orZeroFrom(a, 3.75): one");
        assert(orZeroLess(a) == -5, "orZeroLess(a): one");
        assert(lessOrZero(a) == -2, "lessOrZero(a): one");
        assert(orZeroHigh(a) == 20, "orZeroHigh(a): one");
    }

    {
        const a: number[] = [2147483647, 1, 5];
        assert(orZero(a) == -2147483643, "orZero(a): past the highest");
        assert(intSum(a) == -2147483643, "intSum(a): past the highest");
        assert(orZeroFrom(a, 100) == -2147483543, "orZeroFrom(a, 100): past the highest");
        assert(orZeroFrom(a, -2147483648) == 5, "orZeroFrom(a, -2147483648): past the highest");
        assert(orZeroFrom(a, 3.75) == -2147483640, "orZeroFrom(a, 3.75): past the highest");
        assert(orZeroLess(a) == 2147483643, "orZeroLess(a): past the highest");
        assert(lessOrZero(a) == 2147483644, "lessOrZero(a): past the highest");
        assert(orZeroHigh(a) == -4294967282, "orZeroHigh(a): past the highest");
    }

    {
        const a: number[] = [-2147483648, -1, -9];
        assert(orZero(a) == 2147483638, "orZero(a): past the lowest");
        assert(intSum(a) == 2147483638, "intSum(a): past the lowest");
        assert(orZeroFrom(a, 100) == -2147483558, "orZeroFrom(a, 100): past the lowest");
        assert(orZeroFrom(a, -2147483648) == -10, "orZeroFrom(a, -2147483648): past the lowest");
        assert(orZeroFrom(a, 3.75) == 2147483641, "orZeroFrom(a, 3.75): past the lowest");
        assert(orZeroLess(a) == -2147483638, "orZeroLess(a): past the lowest");
        assert(lessOrZero(a) == 2147483633, "lessOrZero(a): past the lowest");
        assert(orZeroHigh(a) == 8589934561, "orZeroHigh(a): past the lowest");
    }

    {
        const a: number[] = [2147483647, 2147483647, 2147483647, -2147483648, -2147483648, 12];
        assert(orZero(a) == -2147483639, "orZero(a): past both");
        assert(intSum(a) == -2147483639, "intSum(a): past both");
        assert(orZeroFrom(a, 100) == -2147483539, "orZeroFrom(a, 100): past both");
        assert(orZeroFrom(a, -2147483648) == 9, "orZeroFrom(a, -2147483648): past both");
        assert(orZeroFrom(a, 3.75) == -2147483636, "orZeroFrom(a, 3.75): past both");
        assert(orZeroLess(a) == 2147483639, "orZeroLess(a): past both");
        assert(lessOrZero(a) == -2147483628, "lessOrZero(a): past both");
        assert(orZeroHigh(a) == -4294967270, "orZeroHigh(a): past both");
    }

    {
        const a: number[] = [0.5, -0.5, 1.5, 3, -7.25, 2.75];
        assert(orZero(a) == 0, "orZero(a): halves");
        assert(intSum(a) == 0, "intSum(a): halves");
        assert(orZeroFrom(a, 100) == 97, "orZeroFrom(a, 100): halves");
        assert(orZeroFrom(a, -2147483648) == -2147483647, "orZeroFrom(a, -2147483648): halves");
        assert(orZeroFrom(a, 3.75) == 1, "orZeroFrom(a, 3.75): halves");
        assert(orZeroLess(a) == 0, "orZeroLess(a): halves");
        assert(lessOrZero(a) == 15, "lessOrZero(a): halves");
        assert(orZeroHigh(a) == 4, "orZeroHigh(a): halves");
    }

    {
        const a: number[] = [-1, 0.5, 0.5, -3, 0.25, -0.75, 10];
        assert(orZero(a) == 8, "orZero(a): halves below zero");
        assert(intSum(a) == 8, "intSum(a): halves below zero");
        assert(orZeroFrom(a, 100) == 105, "orZeroFrom(a, 100): halves below zero");
        assert(orZeroFrom(a, -2147483648) == -2147483643, "orZeroFrom(a, -2147483648): halves below zero");
        assert(orZeroFrom(a, 3.75) == 10, "orZeroFrom(a, 3.75): halves below zero");
        assert(orZeroLess(a) == -8, "orZeroLess(a): halves below zero");
        assert(lessOrZero(a) == 8, "lessOrZero(a): halves below zero");
        assert(orZeroHigh(a) == 32, "orZeroHigh(a): halves below zero");
    }

    {
        const a: number[] = [4, NaN, 5, 6];
        assert(orZero(a) == 11, "orZero(a): not a number");
        assert(intSum(a) == 11, "intSum(a): not a number");
        assert(orZeroFrom(a, 100) == 11, "orZeroFrom(a, 100): not a number");
        assert(orZeroFrom(a, -2147483648) == 11, "orZeroFrom(a, -2147483648): not a number");
        assert(orZeroFrom(a, 3.75) == 11, "orZeroFrom(a, 3.75): not a number");
        assert(orZeroLess(a) == -11, "orZeroLess(a): not a number");
        assert(lessOrZero(a) == 1, "lessOrZero(a): not a number");
        assert(orZeroHigh(a) == 44, "orZeroHigh(a): not a number");
    }

    {
        const a: number[] = [4, Infinity, 3, -Infinity, 2];
        assert(orZero(a) == 2, "orZero(a): infinite");
        assert(intSum(a) == 2, "intSum(a): infinite");
        assert(orZeroFrom(a, 100) == 2, "orZeroFrom(a, 100): infinite");
        assert(orZeroFrom(a, -2147483648) == 2, "orZeroFrom(a, -2147483648): infinite");
        assert(orZeroFrom(a, 3.75) == 2, "orZeroFrom(a, 3.75): infinite");
        assert(orZeroLess(a) == -2, "orZeroLess(a): infinite");
        assert(lessOrZero(a) == 2, "lessOrZero(a): infinite");
        assert(orZeroHigh(a) == 10, "orZeroHigh(a): infinite");
    }

    {
        const a: number[] = [-0, 4, -0, -4, -0];
        assert(orZero(a) == 0, "orZero(a): minus zero");
        assert(intSum(a) == 0, "intSum(a): minus zero");
        assert(orZeroFrom(a, 100) == 100, "orZeroFrom(a, 100): minus zero");
        assert(orZeroFrom(a, -2147483648) == -2147483648, "orZeroFrom(a, -2147483648): minus zero");
        assert(orZeroFrom(a, 3.75) == 3, "orZeroFrom(a, 3.75): minus zero");
        assert(orZeroLess(a) == 0, "orZeroLess(a): minus zero");
        assert(lessOrZero(a) == -7, "lessOrZero(a): minus zero");
        assert(orZeroHigh(a) == 4, "orZeroHigh(a): minus zero");
    }

    {
        const a: number[] = [9, 4294967296, 7, -4294967296];
        assert(orZero(a) == 16, "orZero(a): two to the 32");
        assert(intSum(a) == 16, "intSum(a): two to the 32");
        assert(orZeroFrom(a, 100) == 116, "orZeroFrom(a, 100): two to the 32");
        assert(orZeroFrom(a, -2147483648) == -2147483632, "orZeroFrom(a, -2147483648): two to the 32");
        assert(orZeroFrom(a, 3.75) == 19, "orZeroFrom(a, 3.75): two to the 32");
        assert(orZeroLess(a) == -16, "orZeroLess(a): two to the 32");
        assert(lessOrZero(a) == -9, "lessOrZero(a): two to the 32");
        assert(orZeroHigh(a) == 64, "orZeroHigh(a): two to the 32");
    }

    {
        const a: number[] = [2147483648, 1, -2147483649, 3];
        assert(orZero(a) == 3, "orZero(a): two to the 31");
        assert(intSum(a) == 3, "intSum(a): two to the 31");
        assert(orZeroFrom(a, 100) == 103, "orZeroFrom(a, 100): two to the 31");
        assert(orZeroFrom(a, -2147483648) == -2147483645, "orZeroFrom(a, -2147483648): two to the 31");
        assert(orZeroFrom(a, 3.75) == 6, "orZeroFrom(a, 3.75): two to the 31");
        assert(orZeroLess(a) == -3, "orZeroLess(a): two to the 31");
        assert(lessOrZero(a) == 12, "lessOrZero(a): two to the 31");
        assert(orZeroHigh(a) == 12, "orZeroHigh(a): two to the 31");
    }

    {
        const a: number[] = [9007199254740992, 3, 1e15, 0.5, 123456789012];
        assert(orZero(a) == 1667209752, "orZero(a): large");
        assert(intSum(a) == 1667209752, "intSum(a): large");
        assert(orZeroFrom(a, 100) == 1667209852, "orZeroFrom(a, 100): large");
        assert(orZeroFrom(a, -2147483648) == -480273897, "orZeroFrom(a, -2147483648): large");
        assert(orZeroFrom(a, 3.75) == 1667209756, "orZeroFrom(a, 3.75): large");
        assert(orZeroLess(a) == -1667209752, "orZeroLess(a): large");
        assert(lessOrZero(a) == 1667209738, "lessOrZero(a): large");
        assert(orZeroHigh(a) == 6668839008, "orZeroHigh(a): large");
    }

    {
        const a: number[] = [1e-300, 5, -1e-300, 2.0000000001];
        assert(orZero(a) == 7, "orZero(a): tiny");
        assert(intSum(a) == 7, "intSum(a): tiny");
        assert(orZeroFrom(a, 100) == 107, "orZeroFrom(a, 100): tiny");
        assert(orZeroFrom(a, -2147483648) == -2147483641, "orZeroFrom(a, -2147483648): tiny");
        assert(orZeroFrom(a, 3.75) == 10, "orZeroFrom(a, 3.75): tiny");
        assert(orZeroLess(a) == -7, "orZeroLess(a): tiny");
        assert(lessOrZero(a) == 14, "lessOrZero(a): tiny");
        assert(orZeroHigh(a) == 28, "orZeroHigh(a): tiny");
    }

    {
        const a: number[] = mixed(1000, 0);
        assert(orZero(a) == -76665, "orZero(a): many");
        assert(intSum(a) == -76665, "intSum(a): many");
        assert(orZeroFrom(a, 100) == -76565, "orZeroFrom(a, 100): many");
        assert(orZeroFrom(a, -2147483648) == 2147406983, "orZeroFrom(a, -2147483648): many");
        assert(orZeroFrom(a, 3.75) == -76662, "orZeroFrom(a, 3.75): many");
        assert(orZeroLess(a) == 76665, "orZeroLess(a): many");
        assert(lessOrZero(a) == 259396, "lessOrZero(a): many");
        assert(orZeroHigh(a) == -207918, "orZeroHigh(a): many");
    }

    {
        const a: number[] = mixed(1000, 10);
        assert(orZero(a) == -76567, "orZero(a): many, some with a half");
        assert(intSum(a) == -76567, "intSum(a): many, some with a half");
        assert(orZeroFrom(a, 100) == -76467, "orZeroFrom(a, 100): many, some with a half");
        assert(orZeroFrom(a, -2147483648) == 2147406986, "orZeroFrom(a, -2147483648): many, some with a half");
        assert(orZeroFrom(a, 3.75) == -76564, "orZeroFrom(a, 3.75): many, some with a half");
        assert(orZeroLess(a) == 76567, "orZeroLess(a): many, some with a half");
        assert(lessOrZero(a) == 259299, "lessOrZero(a): many, some with a half");
        assert(orZeroHigh(a) == -207601, "orZeroHigh(a): many, some with a half");
    }

    {
        const a: number[] = mixed(333, 1);
        assert(orZero(a) == -115830, "orZero(a): many, all with a half");
        assert(intSum(a) == -115830, "intSum(a): many, all with a half");
        assert(orZeroFrom(a, 100) == -115730, "orZeroFrom(a, 100): many, all with a half");
        assert(orZeroFrom(a, -2147483648) == 2147367504, "orZeroFrom(a, -2147483648): many, all with a half");
        assert(orZeroFrom(a, 3.75) == -115827, "orZeroFrom(a, 3.75): many, all with a half");
        assert(orZeroLess(a) == 115830, "orZeroLess(a): many, all with a half");
        assert(lessOrZero(a) == -135352, "lessOrZero(a): many, all with a half");
        assert(orZeroHigh(a) == -325190, "orZeroHigh(a): many, all with a half");
    }

    print("done.");
}
