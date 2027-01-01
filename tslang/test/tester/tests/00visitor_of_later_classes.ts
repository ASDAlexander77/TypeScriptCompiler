// A generic interface whose methods take classes declared further down (#3040): it had no such member
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

interface Visitor<R> { circle(s: Circle): R; square(s: Square): R; }

class Area implements Visitor<number> {
    circle(s: Circle): number { return s.r * 3; }
    square(s: Square): number { return s.a * s.a; }
}

class Name implements Visitor<string> {
    circle(s: Circle): string { return "circle " + s.r; }
    square(s: Square): string { return "square " + s.a; }
}

abstract class Shape { abstract accept<R>(v: Visitor<R>): R; }

const area: Visitor<number> = new Area();

class Circle extends Shape {
    constructor(public r: number) { super(); }
    accept<R>(v: Visitor<R>): R { return v.circle(this); }
}

class Square extends Shape {
    constructor(public a: number) { super(); }
    accept<R>(v: Visitor<R>): R { return v.square(this); }
}

same("circle", `${new Circle(2).accept(area) + 1}`, "7");
same("square", `${new Square(3).accept(new Area())}`, "9");
same("names", new Circle(2).accept(new Name()) + ", " + new Square(3).accept(new Name()), "circle 2, square 3");
const shapes: Shape[] = [new Circle(1), new Square(2)];
let all = "";
for (const s of shapes) all += s.accept(new Name()) + ";";
same("all", all, "circle 1;square 2;");
print("done.");
