// A call's result that lends back what a local holds, kept in a second local (#2411): `for (const obj of this.objects) {
// const model = obj.animation.transformation(t); ... }` - `for...of` holds the array in a local of its own - was "a value
// that borrows 'this.objects' cannot be stored, returned or captured" under -mm=own, where the loop by an index compiled.
class Animation {
    private matrix: number[] = [1.0, 2.0];
    transformation(t: number) {
        this.matrix = [this.matrix[0] * t, this.matrix[1]];
        return this.matrix;
    }
    plain() {
        return this.matrix;
    }
}

class Obj {
    animation: Animation;
    model: number[] = [];
    constructor(a: Animation) {
        this.animation = a;
    }
}

class Sim {
    objects: Obj[] = [];

    update(t: number) {
        for (const obj of this.objects) {
            const model = obj.animation.transformation(t);
            const m: number[] = [];
            m.push(model[0]);
            obj.model = m;
        }
    }

    // through a local of the animation, and a `let`
    sum() {
        let sum = 0.0;
        for (const obj of this.objects) {
            const a = obj.animation;
            let x = a.plain();
            sum += x[0] + x[1];
        }
        return sum;
    }

    // ...of a local the program declares
    first() {
        let o = this.objects[0];
        const x = o.animation.plain();
        return x[0] + x.length;
    }

    byIndex() {
        const os = this.objects;
        let sum = 0.0;
        for (let i = 0; i < os.length; i++) {
            const x = os[i].animation.plain();
            sum += x[1];
        }
        return sum;
    }

    // the objects given up after the loop, and read again by the next one: each round's local is made again
    rounds() {
        let sum = 0.0;
        for (let q = 0; q < 3; q++) {
            for (const obj of this.objects) {
                const x = obj.animation.plain();
                sum += x[0];
            }
            this.objects = [new Obj(new Animation()), new Obj(new Animation())];
        }
        return sum;
    }
}

function main() {
    const s = new Sim();
    s.objects.push(new Obj(new Animation()));
    s.objects.push(new Obj(new Animation()));
    s.update(3.0);
    s.update(2.0);
    assert(s.objects[0].model[0] == 6 && s.objects[1].model[0] == 6);
    assert(s.sum() == 16 && s.first() == 8 && s.byIndex() == 4);
    assert(s.rounds() == 16);
    print("done.");
}
