// -mm=own, a module given own_facts246_virtual_lib.ts's object with --own-facts (TSLANG 246): `shapeOf(3).at(1.0)`
// calls Shape.at through the vtable, and Shape.at returns a value its caller owns. The default library's
// JsonValue.at, which lends its result, shares only the member name: it is not a method of Shape, and the call's
// result is still given back. Taken for JsonValue's, every turn of the loop leaked a Shape.
import { Shape, shapeOf, Paint, Sink } from "./own_facts246_virtual_lib";

class Layer {
    put(sink: Sink, s: number, shape: Shape, paint: Paint): void {
        if (s > 0.0) sink.add(shape, paint);
        else sink.add(shape.mirror(), paint);
    }
    run(sink: Sink, paint: Paint): void {
        for (let i = 0; i < 300000; i++) {
            const s = i % 2 === 0 ? 1.0 : -1.0;
            this.put(sink, s, shapeOf(3).at(1.0), paint.withFn(2, (x: number): number[] => [x + 1.0]));
        }
    }
}

function main() {
    const sink = new Sink();
    new Layer().run(sink, new Paint());
    const j = JsonValue.parse("[1, 2]");
    print(sink.out[0], sink.out[1], j.length);
    print("done.");
}
