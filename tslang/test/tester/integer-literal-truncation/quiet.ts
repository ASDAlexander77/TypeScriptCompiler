// None of these drops a fraction it was not asked to drop: no warning.
function quiet() {
    let n = 0;
    n += 1;
    n = n * 2;
    n = 3.0;
    let declared: s32 = 0;
    declared = 2.5;
    let f = 0.0;
    f += 1.5;
    let typed: number = 0;
    typed += 1.5;
    return n + declared + f + typed;
}

print(quiet());

// fields: a declared number, a float literal, whole numbers into an s32 field - no warning
class Fields {
    typed: number = 0;
    float = 0.0;
    count = 0;
    step(d: number): void {
        this.typed += d;
        this.float += d;
        this.count += 1;
    }
}
const fields = new Fields();
fields.step(0.5);
print(fields.typed, fields.float, fields.count);

// whole numbers lose nothing, however they are made; a list and an object of a written type keep fractions
function whole(a: number, b: number): number {
    let n = 0;
    const list = [1, 2], o = { n: 0 };
    n = list.length * 2 - n;
    list[0] = n + 3;
    list.push(n % 2);
    o.n += list[0];
    const typed: number[] = [0, 0], to: { n: number } = { n: 0 };
    typed[0] = a;
    typed.push(b);
    to.n = a;
    const mixed = [0, 0.5];
    mixed[0] = a;
    return n + o.n + typed[0] + to.n + mixed[0];
}
print(whole(0.5, 1.5));
