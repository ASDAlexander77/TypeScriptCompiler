// a class whose fields name a type twice before a class this module does not export
// (import_class_field_types.ts): the declarations must declare that class too
class Anchor {
    constructor(public z: number) {}
}

export namespace F {
    export class Track {
        private slots: int[] = [];
        private lists: int[][] = [];
        private anchors: Anchor[] = [];

        add(z: number) {
            this.slots.push(1);
            this.lists.push([1]);
            this.anchors.push(new Anchor(z));
        }

        sum() {
            let s = 0.0;
            for (const a of this.anchors) {
                s += a.z;
            }

            return s + this.slots.length + this.lists.length;
        }
    }
}
