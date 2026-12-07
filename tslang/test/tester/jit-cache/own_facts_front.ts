// The module own_facts_main.ts imports (TSLANG 259): a method that changes only its own object's fields.
@final
export class Front {
    private faces: number[] = [];
    load() {
        this.faces.push(2.0);
    }
    count(): number {
        return this.faces.length;
    }
}
