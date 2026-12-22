// #2403: a number read out of an `any` answers for a number and an integer in a short function that is inlined, and for
// everything else in the long one. Each kind of value gives what it gave before.
class WithValueOf {
    constructor(private n: number) {}
    valueOf(): number { return this.n; }
}

function num(a: any): number {
    return <number>a;
}

function sum(n: number): number {
    let t: number = 0;
    for (let i = 0; i < n; i++) {
        const a: any = i * 0.5;
        t += <number>a;
    }

    return t;
}

function main() {
    assert(num(1.5) == 1.5);
    assert(num(7) == 7);
    assert(num(-3) == -3);
    assert(num(<i64>5000000000) == 5000000000);
    assert(num(<u32>4000000000) == 4000000000);
    assert(num(<f32>0.25) == 0.25);
    assert(num(<u8>200) == 200);
    assert(num(<i16>-5) == -5);
    assert(num(true) == 1);
    assert(num("42") == 42);
    assert(isNaN(num(undefined)));
    assert(num(new WithValueOf(9)) == 9);
    assert(num({ valueOf() { return 11; } }) == 11);
    assert(num({ valueOf() { return 1.25; } }) == 1.25);
    assert(sum(1000) == 249750);
    print("done.");
}
