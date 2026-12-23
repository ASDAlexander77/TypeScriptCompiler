// #2411: a call's result kept in a local of a loop's own local, and stored: it would have two owners
class Animation {
    matrix: number[] = [1.0, 2.0];
    plain() {
        return this.matrix;
    }
}

class Obj {
    animation: Animation;
    constructor(a: Animation) {
        this.animation = a;
    }
}

class Sim {
    objects: Obj[] = [];
    last: number[] = [];
    run() {
        for (const obj of this.objects) {
            const x = obj.animation.plain();
            this.last = x;
        }
    }
}

function main() {
    const s = new Sim();
    s.objects.push(new Obj(new Animation()));
    s.run();
    print(s.last.length);
}
