// `x.constructor.name` and `x.constructor === B`: the object's actual class (#1691)

class Animal {
    describe() {
        return this.constructor.name + "!";
    }

    isPlain() {
        return this.constructor === Animal;
    }
}

class Dog extends Animal {
}

class Puppy extends Dog {
    age = 1;
}

class Box<T> {
    constructor(public value: T) {
    }
}

namespace shapes {
    export class Circle {
        radius = 1;
    }
}

const dog = new Dog();
const animals: Animal[] = [new Animal(), new Dog(), new Puppy()];
let names = "";
for (const animal of animals) names += animal.constructor.name + ";";
assert(names == "Animal;Dog;Puppy;", "names");
assert(animals[2].describe() == "Puppy!", "this");
assert(animals[0].isPlain() && !animals[1].isPlain(), "this compared");
assert(animals[1].constructor === Dog && animals[1].constructor !== Animal, "a class");
assert(animals[2].constructor !== Dog && Puppy === animals[2].constructor, "its own class only");
assert(animals[1].constructor === dog.constructor && animals[0].constructor !== animals[1].constructor, "two objects");
const box = new Box<number>(1);
assert(box.constructor.name == "Box" && box.constructor === Box, "a generic");
const circle = new shapes.Circle();
assert(circle.constructor.name == "Circle", "in a namespace");
assert(circle.constructor === shapes.Circle, "compared in a namespace");
print("done.");
