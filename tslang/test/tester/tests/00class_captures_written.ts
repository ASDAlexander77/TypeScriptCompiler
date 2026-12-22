// #2364: a local the function, or a member of the class, writes is one variable for all of them. (Not under -mm=own, whose
// instances hold copies: class_capture_written_error.)
function shared() {
    let total: number = 0;
    class Acc {
        add(n: number) { total += n; }
        get now() { return total; }
    }

    const a = new Acc();
    const b = new Acc();
    a.add(2);
    b.add(10);
    assert(total == 12, "written by a member");
    total = 100;
    assert(a.now == 100 && b.now == 100, "written by the function");
    return a;
}

function perTurn() {
    let text = "";
    for (let i = 0; i < 3; i++) {
        class Item {
            get() { return i; }
        }

        text += new Item().get() + ",";
    }

    return text;
}

function helpers(scale: number) {
    const times = (n: number) => n * scale;
    function area(n: number) { return times(n) * n; }
    class Square {
        constructor(private side: number) {}
        area() { return area(this.side); }
    }

    return new Square(3).area();
}

// a class declared in a class's member: the private members of both. (-mm=own: an instance can't own the object that made it)
class Service {
    constructor(private prefix: string) {}
    build() {
        const self = this;
        return class {
            go(n: number) { return self.prefix + n; }
        };
    }
}

// ...and of a block of the module's code
const blockValues: number[] = [];
for (let i = 0; i < 3; i++) {
    class InBlock {
        f = i;
        tens() { return i * 10; }
    }

    const made = new InBlock();
    blockValues.push(made.f + made.tens());
}

function main() {
    assert(blockValues[0] == 0 && blockValues[1] == 11 && blockValues[2] == 22, "a class in a block of the module");
    const service = new Service("p");
    const Job = service.build();
    assert(new Job().go(1) == "p1", "private member of the class around");
    const acc = shared();
    acc.add(1);
    assert(acc.now == 101, "after the function returned");

    assert(perTurn() == "0,1,2,", "each turn its own");
    assert(helpers(2) == 18, "a function that captures, called by a member");
    print("done.");
}
