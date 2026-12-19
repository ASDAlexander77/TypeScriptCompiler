// A call of an overloaded method that no overload takes is refused, naming the overloads.
class Text {
    add(n: number): string {
        return "#" + n;
    }

    add(s: string): string {
        return "+" + s;
    }
}

function main() {
    const t = new Text();
    print(t.add(true));
}
