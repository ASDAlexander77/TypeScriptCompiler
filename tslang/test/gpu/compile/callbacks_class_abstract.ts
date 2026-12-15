// gpuMap's results are made as objects of the class its function returns: not an abstract one
abstract class Shape { constructor(public size: number) {} abstract area(): number; }
class Square extends Shape { area() { return this.size * this.size; } }
function main() {
    const xs: number[] = [1, 2, 3];
    const shapes = gpuMap(xs, (x: number): Shape => new Square(x));
}
