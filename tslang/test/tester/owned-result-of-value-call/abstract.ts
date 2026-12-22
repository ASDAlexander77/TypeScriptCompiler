// #2402: an abstract getter and an abstract method are never run: what a call finds is an override
abstract class Animal {
    abstract get title(): string;
    abstract sound(): string;
}

class Dog extends Animal {
    constructor(private n: number) { super(); }
    get title(): string { return "dog" + this.n; }
    sound(): string { return "woof" + this.n; }
}

function use(f: () => string): number {
    return f().length;
}

function useVirtual(a: Animal): number {
    return a.sound().length;
}

function main() {
    for (let i = 0; i < 10; i++) assert(use(() => "ab" + i) == 3);
    const animals: Animal[] = [new Dog(1), new Dog(22)];
    assert(useVirtual(animals[0]) == 5);
    assert(animals[1].title == "dog22");
    print("done.");
}
