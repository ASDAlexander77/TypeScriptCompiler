// A caught object kept in a variable and thrown again later, and an object thrown through a `finally` that yields or
// awaits. Under -mm=own the first stopped the program ("cannot copy an 'any' that holds an object": the throw moved the
// variable's value on some paths only, and a `catch` around it went on to the variable's release), and the second was a
// compile error ("thrown through a finally block that yields/awaits is not supported"), the finally keeping what was
// thrown in an `any` of its own the same way. Also `[t, this.e] = [this.e, t]` of an `any` field holding an object.
class Failure {
    constructor(public code: number, public text: string) {}
}

function failsSync(code: number): number { throw new Failure(code, "f" + code); }

function viaMid(code: number): number { return code > 0 ? failsSync(code) : 0; }

class W {
    boom(code: number): number { return code; }
}

class V extends W {
    boom(code: number): number { throw new Failure(code, "v"); }
}

class Holder {
    e: any = <any>0;
    take(): any {
        let t: any = <any>0;
        [t, this.e] = [this.e, t];
        return t;
    }
}

// kept in a function-level `let`, thrown inside another try
function keptThenThrown(code: number, throwIt: boolean): number {
    let m = 0;
    let er: any = <any>0;
    let result: number = 0;
    try {
        try { failsSync(code); } catch (x) { er = x; m = 1; }
        if (m === 1 && throwIt) throw er;
        result = -1;
    } catch (e) {
        result = (<Failure>e).code;
    }

    return result;
}

function* yieldingFinally(code: number) {
    try {
        yield 1;
        if (code > 0) throw new Failure(code, "g");
        yield 2;
    } finally {
        yield 3;
    }
}

function* callInYieldingFinally(w: W, code: number) {
    try {
        yield 1;
        viaMid(code);
        w.boom(code);
        yield 2;
    } finally {
        yield 3;
    }
}

async function later(n: number): Promise<number> { return n; }

async function awaitingFinally(code: number): Promise<number> {
    let n: number = 0;
    try {
        if (code > 0) failsSync(code);
        n = 1;
    } finally {
        n = n + await later(10);
    }

    return n;
}

function main() {
    assert(keptThenThrown(8, true) == 8, "kept, then thrown inside another try");
    assert(keptThenThrown(8, false) == -1, "kept, not thrown");

    let sum: number = 0;
    for (let i = 1; i <= 4; i++) {
        sum += keptThenThrown(i, true);
    }
    assert(sum == 10, "kept, then thrown, in a loop");

    let seen = "";
    let code: number = 0;
    try {
        for (const v of yieldingFinally(5)) seen += v;
    } catch (e) {
        code = (<Failure>e).code;
    }
    assert(seen == "13" && code == 5, "thrown through a finally that yields");

    seen = "";
    for (const v of yieldingFinally(0)) seen += v;
    assert(seen == "123", "a finally that yields, nothing thrown");

    seen = "";
    code = 0;
    try {
        for (const v of callInYieldingFinally(new W(), 6)) seen += v;
    } catch (e) {
        code = (<Failure>e).code;
    }
    assert(seen == "13" && code == 6, "a call that throws, through a finally that yields");

    seen = "";
    code = 0;
    try {
        for (const v of callInYieldingFinally(new V(), -7)) seen += v;
    } catch (e) {
        code = (<Failure>e).code;
    }
    assert(seen == "13" && code == -7, "an override that throws, called through the base class");

    code = 0;
    try {
        await awaitingFinally(9);
    } catch (e) {
        code = (<Failure>e).code;
    }
    assert(code == 9, "thrown through a finally that awaits");
    assert(await awaitingFinally(0) == 11, "a finally that awaits, nothing thrown");

    const h = new Holder();
    h.e = <any>new Failure(12, "h");
    const taken = h.take();
    assert((<Failure>taken).code == 12, "an `any` field exchanged with a local");

    print("done.");
}
