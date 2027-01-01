// where no object of a union's other types has the key, `"fly" in v` is the comparison of its tag it was (#2927)
interface Fish { swim(): number }
interface Bird { fly(): number }

class Trout implements Fish {
    depth = 1;
    swim() { return this.depth; }
}

class Lark implements Bird {
    height = 2;
    fly() { return this.height; }
}

export function oneTag(pet: Fish | Bird): number {
    return "fly" in pet ? pet.fly() : pet.swim();
}

assert(oneTag(new Trout()) == 1);
assert(oneTag(new Lark()) == 2);
print("done.");
