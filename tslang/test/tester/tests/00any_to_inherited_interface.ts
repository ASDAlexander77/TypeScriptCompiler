// `any` to an interface that the class has through another one it implements (`Loud extends Speaker`),
// directly or through its base class, from a class object and from an interface value
interface Speaker {
    speak(): string;
}

interface Loud extends Speaker {
    volume(): number;
}

interface Louder extends Loud {
    boost(): number;
}

class Horn implements Loud {
    speak() {
        return "honk";
    }

    volume() {
        return 11;
    }
}

class Siren implements Louder {
    speak() {
        return "wail";
    }

    volume() {
        return 12;
    }

    boost() {
        return 2;
    }
}

class FogHorn extends Horn {
    speak() {
        return "booom";
    }
}

function main() {
    const h = <Speaker><any>new Horn();
    assert(h.speak() == "honk");

    const s = <Speaker><any>new Siren();
    assert(s.speak() == "wail");
    const l = <Loud><any>new Siren();
    assert(l.volume() == 12);

    const f = <Speaker><any>new FogHorn();
    assert(f.speak() == "booom");

    const loud: Loud = new Horn();
    const fromInterface = <Speaker><any>loud;
    assert(fromInterface.speak() == "honk");

    print("done.");
}
