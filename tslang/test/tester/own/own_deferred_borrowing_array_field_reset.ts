// -mm=own: accepted since deferred releases (TSLANG 247): the assignment's release of the field's old value,
// which a local still uses, is kept in a temporary and freed at the function's exit. Was own_err_borrowing_array_field_reset:
// TSLANG_ISSUES 55: an array literal of fields, a field written before a read out of the array.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class Pipe {
    id: int = 3;
}
class K {
    a: Pipe = new Pipe();
    b: Pipe = new Pipe();
    run(): int {
        const xs = [this.a, this.b];
        this.a = new Pipe();
        this.a.id = 7;
        churn();
        return xs[0].id * 10 + this.a.id;
    }
}
function main() {
    let t: int = 0;
    for (let i: int = 0; i < 1000; i++) t += new K().run();
    print(new K().run(), t);
}
