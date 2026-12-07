// Classes of a module the JIT cache declares (jit-cache-reached.cmake): some the program never names but reaches all
// the same, through an interface they implement or a class they extend, and one nothing reaches.
export interface Speaker {
    speak(): string;
}

// reached only as a Speaker
export class Dog implements Speaker {
    sound = "woof";

    speak() {
        return this.sound;
    }
}

export function makeSpeaker(): Speaker {
    return new Dog();
}

// a Dog as `any`: the cast to Speaker finds Dog's
export function makeAny(): any {
    return new Dog();
}

export class Base {
    name(): string {
        return "base";
    }
}

// reached only as a Base: its method is the one called, its field released with it
export class Derived extends Base {
    label = "derived";

    name(): string {
        return this.label;
    }
}

export function makeBase(): Base {
    return new Derived();
}

// nothing names it, extends it or is extended by it
export class Unused {
    x = 1;
}
