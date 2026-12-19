// A class object given to a type literal that declares methods (`{ describe(): string }`): its own methods, called on
// it (#1954: "field "describe" can't be found in class 'Sq'"). Also through a factory, alone and in an array of them,
// where the arrow takes its result type from the array's element type. (Not -mm=own; see 00class_to_type_literal_error.)
class Sq {
    side = 2;
    describe() {
        return "sq" + this.side;
    }

    area(k: number) {
        return this.side * this.side * k;
    }
}

interface D {
    describe(): string;
}

function main() {
    const s = new Sq();
    const d: { describe(): string; area(k: number): number } = s;
    s.side = 3;
    assert(d.describe() == "sq3" && d.area(2) == 18, "the object's methods, on it");

    const make: () => { describe(): string } = () => new Sq();
    assert(make().describe() == "sq2", "a factory");

    const factories: (() => { describe(): string })[] = [() => new Sq(), () => ({ describe: () => "c" })];
    let all = "";
    for (const f of factories) all += f().describe() + ";";
    assert(all == "sq2;c;", "an array of factories");

    const toInterface: (() => D)[] = [() => new Sq()];
    assert(toInterface[0]().describe() == "sq2", "an array of factories of an interface");
    print("done.");
}
