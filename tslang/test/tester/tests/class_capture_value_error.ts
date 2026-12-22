// A class that holds locals of its function, given as a value of a constructor type, which has no place for them (#2364)
interface Shape { area(): number }

function shapes(scale: number): new () => Shape {
    class Square implements Shape {
        area() { return scale; }
    }

    return Square;
}

print(new (shapes(2))().area());
