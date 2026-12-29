// -mm=rc, own: a loop at the top level of a program gives back what its variables held (#2685), leaked a value each turn
function* texts(n: number) {
    for (let i = 0; i < n; i++) {
        const x = "text " + i;
        yield x;
    }
}

let total = 0;
for (let s = "a" + total, i = 0; i < 3; i++) {
    total += s.length;
    s = s + "b" + i;
}

assert(total == 12, "a text");

for (let s = "a" + total; s.length < 8; s = s + "q") {
    total++;
}

assert(total == 17, "a text that grows");

for (const f of texts(5)) {
    total += f.length;
}

assert(total == 47, "a generator");

for (const f of texts(5)) {
    if (f == "text 3") break;
    total += f.length;
}

assert(total == 65, "left early");

outer: for (const f of texts(3)) {
    for (const g of texts(3)) {
        if (g == "text 1") continue outer;
        total += f.length + g.length;
    }
}

assert(total == 101, "nested");

class Item {
    name = "i" + total;
}

for (let c = new Item(), i = 0; i < 3; i++) {
    total += c.name.length;
    c = new Item();
}

assert(total == 113, "an object");

print("done.");
