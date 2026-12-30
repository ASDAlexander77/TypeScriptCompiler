// A field an untyped literal makes `null` (or `undefined`) is of the type the variable is given to: the variable is that
// object. It was a field of the type null, the object was copied, and what was written to one was lost to the other

type Node1 = { v: string; next: Node1 | null };
interface Node2 { v: string; next?: Node2 }

class ListAny {
    head: { v: string; next: any } | null = null;
    add(v: string) {
        const node = { v, next: null };
        if (!this.head) this.head = node;
        else {
            let c = this.head;
            while (c.next) c = c.next;
            c.next = node;
        }
        return this;
    }
    text() {
        let s = "";
        let c = this.head;
        while (c) {
            s += c.v;
            c = c.next;
        }
        return s;
    }
}

class ListTyped {
    head: Node1 | null = null;
    last: Node1 | null = null;
    add(v: string) {
        const node = { v, next: null };
        if (this.last) this.last.next = node;
        else this.head = node;
        this.last = node;
        return this;
    }
    text() {
        let s = "";
        for (let c = this.head; c; c = c.next) s += c.v;
        return s;
    }
}

class ListOptional {
    head: Node2 | undefined;
    add(v: string) {
        const node = { v, next: undefined };
        if (!this.head) this.head = node;
        else {
            let c = this.head;
            while (c.next) c = c.next;
            c.next = node;
        }
        return this;
    }
    text() {
        let s = "";
        let c = this.head;
        while (c) {
            s += c.v;
            c = c.next;
        }
        return s;
    }
}

type Full = { a: number | null; b: string | null; c: number[] | null; e: boolean | null };

function fill(t: Full) {
    t.a = 4;
    t.b = "x";
    t.c = [1, 2];
    t.e = true;
}

function setUser(s: { user: string | null; n: number }) {
    s.user = "bob";
    s.n++;
}

function main() {
    assert(new ListAny().add("a").add("b").add("c").text() == "abc", "a list linked by an any");
    assert(new ListTyped().add("a").add("b").add("c").text() == "abc", "a list linked by its type");
    assert(new ListOptional().add("a").add("b").add("c").text() == "abc", "a list linked by an optional field");

    const t = { a: null, b: null, c: null, e: null };
    fill(t);
    assert(t.a == 4 && t.b == "x" && t.c!.length == 2 && t.e == true, "each kind of a field");

    const st = { user: null, n: 0 };
    setUser(st);
    assert(st.user == "bob" && st.n == 1, "beside a number");

    // one never given stays null
    const only = { v: null };
    assert(only.v === null, "never given");
}

main();
print("done.");
