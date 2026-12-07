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

// reached only as a Speaker, through Dog: it implements nothing itself
export class Puppy extends Dog {
    speak() {
        return "yip";
    }
}

export function makePuppyAny(): any {
    return new Puppy();
}

// an interface extending Speaker, and a class reached only through it as a Speaker
export interface Loud extends Speaker {
    volume(): number;
}

export class Horn implements Loud {
    speak() {
        return "honk";
    }

    volume() {
        return 11;
    }
}

export function makeHornAny(): any {
    return new Horn();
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

// an interface nothing reached names, and its class: the interface is declared, the class is not
export interface Quiet {
    hush(): number;
}

export class Mute implements Quiet {
    hush() {
        return 0;
    }
}
