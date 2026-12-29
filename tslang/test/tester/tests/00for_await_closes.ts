// A loop left before its iterator is done closes it, also a `for await` and one whose body awaits (#2671)

let log = "";

async function* source() {
    try {
        yield 1;
        yield 2;
        yield 3;
    } finally {
        log += "f";
    }
}

function* plain() {
    try {
        yield 1;
        yield 2;
        yield 3;
    } finally {
        log += "p";
    }
}

async function byBreak() {
    for await (const x of source()) {
        log += x;
        if (x == 2) {
            break;
        }
    }
}

async function byReturn(): Promise<number> {
    for await (const x of source()) {
        if (x == 2) {
            return x;
        }
    }

    return 0;
}

async function byThrow() {
    try {
        for await (const x of source()) {
            if (x == 2) {
                throw 1;
            }
        }
    } catch (e) {
        log += "c";
    }
}

async function byLabel() {
    outer: for (let i = 0; i < 2; i++) {
        for await (const x of source()) {
            log += i;
            continue outer;
        }
    }
}

async function toTheEnd(): Promise<number> {
    let n = 0;
    for await (const x of source()) {
        n += x;
    }

    return n;
}

async function bodyAwaits() {
    for (const x of plain()) {
        await 0;
        log += x;
        if (x == 2) {
            break;
        }
    }
}

async function check() {
    await byBreak();
    assert(log == "12f", "break");
    log = "";
    const given = await byReturn();
    assert(given == 2 && log == "f", "return");
    log = "";
    await byThrow();
    assert(log == "fc", "throw");
    log = "";
    await byLabel();
    assert(log == "0f1f", "continue of a loop around");
    log = "";
    const sum = await toTheEnd();
    assert(sum == 6 && log == "f", "to the end");
    log = "";
    await bodyAwaits();
    assert(log == "12p", "a body that awaits");
    print("done.");
}

function main() {
    check();
}
