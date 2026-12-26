// `o.name += x` on a field, a static field or a global grows the text in place between two appends with nothing
// that may see the slot in between (#2488); whatever reads it gets what the program wrote.

class Named {
    name: string = "";
    other: string = "";
    count = 0;

    add(part: string) {
        this.name += part;
    }

    fill(parts: string[]) {
        for (let i = 0; i < parts.length; i++) {
            this.name += parts[i];
            if (this.name.length > 6) break;
        }
    }

    // a call between the read and the store: the callee writes the field
    tricky(): string {
        this.name += this.change();
        return this.name;
    }

    change(): string {
        this.name = "changed";
        return "!";
    }
}

class Keeper {
    static log: string = "";
}

let out = "";
function keep(o: Named, kept: string[]) {
    kept.push(o.name);
}

function rename(o: Named) {
    o.name = "z";
}

function loop(o: Named, n: int): number {
    for (let i = 0; i < n; i++) o.name += "ab";
    return o.name.length;
}

function numbers(o: Named, n: int) {
    for (let i = 0; i < n; i++) {
        o.name += i;
        o.name += ",";
    }
}

function template(o: Named, n: int) {
    for (let i = 0; i < n; i++) o.name = `${o.name}<${i}>`;
}

function aliasKept(o: Named): string {
    o.name += "a";
    o.name += "b";
    const before = o.name;
    o.name += "c";
    o.name += "d";
    return before + "|" + o.name;
}

function seenByCall(o: Named, kept: string[]) {
    for (let i = 0; i < 3; i++) {
        o.name += "x";
        keep(o, kept);
    }
}

function writtenByCall(o: Named): string {
    o.name += "a";
    o.name += "b";
    rename(o);
    o.name += "c";
    return o.name;
}

function twoObjects(a: Named, b: Named): string {
    for (let i = 0; i < 3; i++) {
        a.name += "a";
        b.name += "b";
    }

    return a.name + "|" + b.name;
}

function twoFields(o: Named): string {
    for (let i = 0; i < 3; i++) {
        o.name += "n";
        o.other += "o";
    }

    return o.name + "|" + o.other;
}

function variableChanged(a: Named, b: Named): string {
    let o = a;
    o.name += "1";
    o.name += "2";
    o = b;
    o.name += "3";
    o.name += "4";
    return a.name + "|" + b.name;
}

function selfPart(o: Named): string {
    o.name += "ab";
    o.name += o.name;
    o.name += o.name.length;
    return o.name;
}

function assigned(o: Named): string {
    o.name += "a";
    o.name += "b";
    o.name = "new";
    o.name += "c";
    return o.name;
}

function branches(o: Named, n: int): string {
    for (let i = 0; i < n; i++) {
        if (i % 2 == 0) o.name += "e";
        else o.name += "o";
        if (i == 3) o.name = o.name + "-";
    }

    return o.name;
}

function emit(x: string) {
    out += x;
    Keeper.log += x;
    Keeper.log += ";";
}

function globals(n: int): string {
    for (let i = 0; i < n; i++) {
        out += "g";
        Keeper.log += "s";
    }

    const seen = out;
    out += "!";
    return seen + "|" + out + "|" + Keeper.log;
}

function literal(): string {
    const o = { name: "", n: 0 };
    for (let i = 0; i < 4; i++) {
        o.name += "l";
        o.n++;
    }

    return o.name + o.n;
}

function long(o: Named, n: int): number {
    for (let i = 0; i < n; i++) o.name += "0123456789";
    let sum = 0;
    for (let i = 0; i < o.name.length; i += 1000) if (o.name[i] == "0") sum++;
    return o.name.length + sum;
}

function thrown(o: Named): string {
    try {
        for (let i = 0; i < 5; i++) {
            o.name += "t";
            if (i == 2) throw 1;
        }
    } catch (e: any) {
        o.name += "c";
    }

    return o.name;
}

// through a method, whose builder starts anew at each call: under rc and own a text held once grows where it is
function aliasAcrossMethod(o: Named): string {
    o.add("a");
    o.add("b");
    const before = o.name;
    o.add("c");
    o.add("d");
    return before + "|" + o.name;
}

function piece(i: int): string {
    return "<" + i + ">";
}

// a call in the append's value
function valueFromCall(o: Named, n: int) {
    for (let i = 0; i < n; i++) o.name += piece(i);
}

function manyMethodCalls(n: int): number {
    const o = new Named();
    for (let i = 0; i < n; i++) o.add("0123456789");
    let tens = 0;
    for (let i = 0; i < o.name.length; i += 1000) if (o.name[i] == "0") tens++;
    return o.name.length + tens;
}

function main() {
    assert(loop(new Named(), 1000) == 2000, "a loop of appends");

    let o = new Named();
    numbers(o, 5);
    assert(o.name == "0,1,2,3,4,", "numbers appended");

    o = new Named();
    template(o, 3);
    assert(o.name == "<0><1><2>", "a template");

    assert(aliasKept(new Named()) == "ab|abcd", "a value read before the next append keeps its text");

    o = new Named();
    const kept: string[] = [];
    seenByCall(o, kept);
    assert(kept.length == 3 && kept[0] == "x" && kept[1] == "xx" && kept[2] == "xxx", "a callee keeps what it read");
    assert(o.name == "xxx", "after the calls");

    assert(writtenByCall(new Named()) == "zc", "a callee writes the field");
    assert(twoObjects(new Named(), new Named()) == "aaa|bbb", "two objects");

    o = new Named();
    assert(twoObjects(o, o) == "ababab|ababab", "one object under two names");
    assert(twoFields(new Named()) == "nnn|ooo", "two fields");
    assert(variableChanged(new Named(), new Named()) == "12|34", "the variable given another object");
    assert(selfPart(new Named()) == "abab4", "the field as a part of its own append");
    assert(assigned(new Named()) == "newc", "assigned between appends");
    assert(branches(new Named(), 6) == "eoeo-eo", "appends on two branches");

    o = new Named();
    o.add("a");
    o.add("b");
    o.fill(["c", "d", "e", "f", "g", "h", "i"]);
    assert(o.name == "abcdefg", "in methods");

    o = new Named();
    assert(o.tricky() == "!", "a callee in the append's own value");

    assert(aliasAcrossMethod(new Named()) == "ab|abcd", "a value read between two calls of a method that appends");

    o = new Named();
    valueFromCall(o, 4);
    assert(o.name == "<0><1><2><3>", "a call in the value appended");
    // 4000 calls, not more: under -mm=none nothing is freed and each call of the method makes the text anew, so the
    // memory used grows with the square of the count (20000 calls took 2 GB, the limit of the Android test runner)
    assert(manyMethodCalls(4000) == 40000 + 40, "many calls of a method that appends");

    emit("a");
    emit("b");
    assert(out == "ab" && Keeper.log == "a;b;", "a global and a static field");
    assert(globals(3) == "abggg|abggg!|a;b;sss", "a global read before the next append");

    assert(literal() == "llll4", "a field of an object literal");
    assert(long(new Named(), 4000) == 40000 + 40, "a long text");
    assert(thrown(new Named()) == "tttc", "an append in a try");

    print("done.");
}
