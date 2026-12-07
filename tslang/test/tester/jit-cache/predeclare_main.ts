import { Counter, makeCounter, describe, created, Color, first } from "./predeclare_module";

function main() {
    const counter: Counter = makeCounter();
    counter.add(2);
    counter.add(3);
    print("counts " + counter.get() + " " + counter.total);
    print("created " + created);
    print(describe({ name: "x" }));
    print("color " + Color.Green + " first " + first(3));
}
