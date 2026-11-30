// TSLANG 233: a class with one method of a union parameter, used by declared_method_overloads.ts through a declared
// class that gives it two signatures
export class Fmt {
    tag: string;
    constructor(tag: string) {
        this.tag = tag;
    }

    show(x: number | string, digits?: number): string {
        if (typeof x === "number") {
            return this.tag + ":n" + (digits ?? 0) + "=" + x;
        }

        return this.tag + ":s=" + x;
    }
}
