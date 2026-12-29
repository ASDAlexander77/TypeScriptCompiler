// #2692, #2697: a variable a closure assigns is what it holds now after a call: the text it was tested to be is made of
// a number it was given, a text read as a number throws, and a closure that captured it reads it again too

class C {
    constructor(public v: number) {}
}

function typeName(a: any): string { return typeof a; }

// tested as a text, given a number
function textGivenNumber() {
    let q: number | string = "text";
    const ch = () => { q = 5; };
    const set = () => { q = "text"; };
    if (typeof q === "string") {
        ch();
        assert("" + q == "5", "a concat");
        assert(q + "!" == "5!", "a concat before");
        let s = "a";
        s += q;
        assert(s == "a5", "appended");
        const list = [q];
        assert(`${list[0]}` == "5", "an array");
        const o = { q: q };
        assert(`${o.q}` == "5", "a field");
        assert(`${q}` == "5", "a template");
        assert(typeName(q) == "number", "an any parameter");
        const u: number | string = q;
        assert(typeof u == "number" && u == 5, "a union variable");
        const either = list.length > 0 ? q : 1;
        assert(`${either}` == "5", "a conditional");
        let threw = 0;
        try {
            print(q.length);
        } catch (e) {
            threw++;
        }

        try {
            print(q[0]);
        } catch (e) {
            threw++;
        }

        assert(threw == 2, "a number has no length or characters");
        set();
        assert(q.length == 4 && q[0] == "t", "a text again");
    }
}

// tested as a number, given a text
function numberGivenText() {
    let q: number | string = 5;
    const ch = () => { q = "text"; };
    if (typeof q === "number") {
        ch();
        const u: number | string = q;
        assert(typeof u == "string" && u == "text", "a union variable of a text");
        assert(`${q}` == "text", "a template of a text");
        let threw = false;
        try {
            const n = q + 1;
            print(n);
        } catch (e) {
            threw = true;
        }

        assert(threw, "a text is no number");
    }
}

// tested as a number, given a boolean: a number of it, as JavaScript makes it
function numberGivenBoolean() {
    let q: number | boolean = 5;
    const ch = () => { q = true; };
    if (typeof q === "number") {
        ch();
        assert(q + 1 == 2, "true + 1");
    }
}

function given(a: number): number { return a; }

// tested as a number, given another: a number borrows nothing (-mm=own refused the calls)
function numberGivenNumber() {
    let q: number | string = 5;
    const ch = () => { q = 6; };
    if (typeof q === "number") {
        ch();
        assert(given(q) == 6, "an argument");
        const z = q * 2 + given(q);
        assert(z == 18, "arithmetic");
    }
}

let shared: number | string = 5;
function changeShared() { shared = "text"; }
function moduleToUnion() {
    if (typeof shared === "number") {
        changeShared();
        const u: number | string = shared;
        assert(typeof u == "string" && u == "text", "a union variable of a module's");
    }
}

// a closure that captured it
function captured() {
    let q: number | string = 5;
    let c: C | null = new C(1);
    const ch = () => { q = "text"; c = new C(2); };
    const reset = () => { q = 5; c = new C(1); };
    const returned = (): number | string => {
        if (typeof q === "number") {
            ch();
            return q;
        }

        return 0;
    };
    const read = () => {
        if (typeof q === "number" && c !== null) {
            ch();
            assert(`${q}` == "text", "a captured variable");
            assert(c.v == 2, "a captured object");
        }
    };
    const lost = () => {
        if (c !== null) {
            c = null;
        }

        return c === null;
    };

    assert(returned() == "text", "returned from a closure");
    reset();
    read();
    assert(lost(), "a captured object let go");
}

function main() {
    for (let i = 0; i < 50; i++) {
        textGivenNumber();
        numberGivenText();
        numberGivenBoolean();
        numberGivenNumber();
        shared = 5;
        moduleToUnion();
        captured();
    }

    print("done.");
}

main();
