// Loops over a string's length, which is read from in front of its text (#2424; it was found by a walk to the end). Here is what
// must not be taken for the same string: one appended to, filled in place, or assigned again. The loops over one string
// (string-length-ir.cmake counts the calls in them) give what they always gave.

function countText(s: string): number {
    let n: number = 0;
    for (let i = 0; i < s.length; i++) {
        if (s[i] == "a") n++;
    }

    return n;
}

function twoLoops(s: string): number {
    let n: number = 0;
    for (let r = 0; r < 3; r++) {
        for (let i = 0; i < s.length; i++) {
            if (s[i] == "b") n++;
        }
    }

    return n + s.length;
}

function built(count: int): number {
    let s = "";
    for (let i = 0; i < count; i++) s += i % 2 == 0 ? "a" : "b";
    let n: number = 0;
    for (let r = 0; r < 2; r++) {
        for (let i = 0; i < s.length; i++) {
            if (s[i] == "a") n++;
        }
    }

    return n;
}

// every append makes a longer text, in the same buffer when it has room
function appended(): string {
    let s = "";
    let lengths = "";
    for (let i = 0; i < 12; i++) {
        s += "xy";
        lengths += s.length + ",";
        s += "z";
        lengths += s.length + ";";
    }

    return lengths;
}

function appendWhileReading(): number {
    let s = "ab";
    let n: number = 0;
    for (let i = 0; i < s.length; i++) {
        if (s[i] == "a") n++;
        if (s.length < 20) s += "a";
    }

    return n * 100 + s.length;
}

// one string read in the loop, another appended to
function other(s: string): string {
    let out = "";
    for (let i = 0; i < s.length; i++) {
        out += s[i];
        out += "-";
        if (out.length > 9) out = "";
    }

    return out;
}

function assignedAgain(a: string, b: string): number {
    let s = a;
    let n: number = 0;
    for (let i = 0; i < 4; i++) {
        n = n * 10 + s.length;
        s = i % 2 == 0 ? b : a;
    }

    return n;
}

function put(buffer: i8[], text: string) {
    for (let i = 0; i < text.length; i++) {
        const code: int = text[i];
        buffer[i] = code;
    }

    buffer[text.length] = 0;
}

// a buffer filled again and again, read as a string after each time
function filled(): number {
    let buffer: i8[] = [];
    buffer.length = 64;
    const place: Opaque = Ref(buffer[0]);
    let n: number = 0;
    const texts = ["one", "three", "", "seventeen"];
    for (let i = 0; i < 4; i++) {
        put(buffer, texts[i]);
        const s = <string>place;
        n = n * 10 + s.length;
    }

    put(buffer, texts[0]);
    const first = (<string>place).length;
    put(buffer, texts[1]);
    const second = (<string>place).length;
    return n * 100 + first * 10 + second;
}

function pieces(s: string): number {
    let n: number = 0;
    for (let i = 0; i < 5; i++) {
        const t = s + i;
        n += t.length;
        for (let k = 0; k < t.length; k++) {
            if (t[k] == "3") n += 100;
        }
    }

    return n;
}

function stops(s: string, at: int): number {
    let n: number = 0;
    try {
        for (let i = 0; i < s.length; i++) {
            if (i == at) throw "stop";
            n += s.length;
        }
    } catch (e) {
        n += 1000;
    }

    return n;
}

// the loop is left and entered again with the string built further in between
function buildReadBuild(): string {
    let s = "";
    let seen = "";
    for (let r = 0; r < 3; r++) {
        for (let i = 0; i < 3; i++) s += "a";
        const kept = s;
        for (let i = 0; i < s.length; i++) {
            if (s[i] == "a") seen += r;
        }

        s += "b";
        seen += kept.length + "/" + s.length + " ";
    }

    return seen;
}

function main() {
    assert(countText("banana") == 3, "count");
    assert(countText("") == 0, "count of nothing");
    assert(twoLoops("abcb") == 10, "two loops");
    assert(built(1000) == 1000, "built");
    assert(appended() == "2,3;5,6;8,9;11,12;14,15;17,18;20,21;23,24;26,27;29,30;32,33;35,36;", "appended");
    assert(appendWhileReading() == 1920, "append while reading");
    assert(other("abcdefg") == "f-g-", "other");
    assert(assignedAgain("ab", "cde") == 2323, "assigned again");
    assert(filled() == 350935, "filled");
    assert(pieces("ab") == 115, "pieces");
    assert(stops("abcd", 2) == 1008 && stops("abcd", 9) == 16, "stops");
    assert(buildReadBuild() == "0003/4 1111117/8 22222222211/12 ", "build, read, build");
    print("done.");
}
