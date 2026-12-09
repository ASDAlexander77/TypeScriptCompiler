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
