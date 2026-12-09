// A caught object kept in a generator's variable and thrown after a yield, and a generator variable thrown directly.
// A generator's variables are fields of the generator object, and its catch variables were too. Under -mm=own the
// assignment from the catch variable and the throw both copied the `any` ("cannot copy an 'any' that holds an object"),
// which stopped the program.
class Failure {
    constructor(public code: number, public text: string) {}
}

function failsSync(code: number): number { throw new Failure(code, "f" + code); }

// kept in a generator variable in a catch, thrown after a yield
function* keptThenThrown(code: number) {
    let e: any = <any>0;
    let m = 0;
    try { failsSync(code); } catch (x) { e = x; m = 1; }
    yield 1;
    if (m === 1) throw e;
    yield 2;
}

// the same, the throw inside another try of the generator
function* keptThenCaught(code: number) {
    let e: any = <any>0;
    let m = 0;
    let result = 0;
    try {
        try { failsSync(code); } catch (x) { e = x; m = 1; }
        yield 1;
        if (m === 1) throw e;
        yield 2;
    } catch (e2) {
        result = (<Failure>e2).code;
    }

    yield result;
}

// a generator variable thrown directly
function* thrownVariable(code: number) {
    const f: any = <any>new Failure(code, "d");
    yield 1;
    if (code > 0) throw f;
    yield 2;
}

// a string thrown, caught in the generator and read again: the variable keeps it (a copy is thrown)
function* readAfterThrow(code: number) {
    const e: any = <any>("s" + code);
    let caught = "";
    yield 1;
    try { throw e; } catch (e2) { caught = <string>e2; }
    yield 2;
    assert(caught == "s" + code && <string>e == "s" + code, "a string thrown is still in its variable");
}

// a throw a loop comes back to, of a variable declared outside the loop: each throw is a copy
function* thrownTwice(code: number) {
    const e: any = <any>("s" + code);
    let caught = "";
    yield 1;
    for (let i = 0; i < 2; i++) {
        try { throw e; } catch (e2) { caught += <string>e2; }
    }

    assert(caught == "s" + code + "s" + code, "a string thrown twice by a loop");
    yield 2;
}

// a generator method and a generator expression
class Source {
    *items(code: number) {
        const f: any = <any>new Failure(code, "m");
        yield 1;
        if (code > 0) throw f;
        yield 2;
    }
}

const expression = function* (code: number) {
    const f: any = <any>new Failure(code, "x");
    yield 1;
    if (code > 0) throw f;
    yield 2;
};

// a caught object read in its catch clause, and another thrown after a yield in the try around it
function* caughtThenThrownAgain(code: number) {
    let n = 0;
    try {
        try { failsSync(code); } catch (x) { n = (<Failure>x).code; }
        yield n;
        failsSync(code + 1);
        yield -1;
    } catch (y) {
        n = (<Failure>y).code;
    }

    yield n;
}

// kept in a loop, each one thrown and caught in the generator
function* keptInLoop(count: number) {
    let sum = 0;
    for (let i = 1; i <= count; i++) {
        let e: any = <any>0;
        try { failsSync(i); } catch (x) { e = x; }
        yield i;
        try { throw e; } catch (e2) { sum += (<Failure>e2).code; }
    }

    yield sum;
}

function main() {
    let seen = "";
    try {
        for (const v of keptThenThrown(7)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "1!7f7", "kept in a catch, thrown after a yield");

    seen = "";
    try {
        for (const v of keptThenCaught(8)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "18", "kept in a catch, thrown after a yield inside a try");

    seen = "";
    try {
        for (const v of thrownVariable(9)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "1!9d", "a generator variable thrown");

    seen = "";
    try {
        for (const v of thrownVariable(0)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "12", "a generator variable not thrown");

    seen = "";
    try {
        for (const v of readAfterThrow(6)) seen += v;
    } catch (e) {
        seen += "!";
    }
    assert(seen == "12", "a string thrown and caught in the generator");

    seen = "";
    try {
        for (const v of thrownTwice(6)) seen += v;
    } catch (e) {
        seen += "!";
    }
    assert(seen == "12", "a string thrown twice and caught in the generator");

    seen = "";
    try {
        for (const v of new Source().items(2)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "1!2m", "a generator method's variable thrown");

    seen = "";
    try {
        for (const v of expression(3)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "1!3x", "a generator expression's variable thrown");

    seen = "";
    try {
        for (const v of caughtThenThrownAgain(3)) seen += v;
    } catch (e) {
        seen += "!";
    }
    assert(seen == "34", "caught, then another thrown after a yield");

    seen = "";
    try {
        for (const v of keptInLoop(3)) seen += v;
    } catch (e) {
        seen += "!" + (<Failure>e).code + (<Failure>e).text;
    }
    assert(seen == "1236", "kept and thrown in a loop");

    // a generator left before its end frees what it kept
    const g = keptThenThrown(5);
    g.next();

    print("done.");
}
