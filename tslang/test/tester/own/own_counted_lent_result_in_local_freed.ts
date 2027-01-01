// Refused before #2978: what a call hands back of what it was given is now counted where neither a move nor a borrow is
// proven (own warns), and the output is what gc prints. What it was written for:
// #2411: a call's result kept in a local of a loop's own local, used after what it borrows is replaced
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
            obj.animation = new Animation();
            print(x[0]);
        }
    }
}

function main() {
    const s = new Sim();
    s.objects.push(new Obj(new Animation()));
    s.run();
    print(s.last.length);
}
