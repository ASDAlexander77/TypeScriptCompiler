// TSLANG 233: a class with several constructors (each one a function: `constructor`, `constructor#1`) and a class with
// overload signatures of one constructor and one method, imported by import_ctor_overloads.ts
export class Two {
    v: string;
    constructor(x: number) {
        this.v = "n" + x;
    }
    constructor(x: string) {
        this.v = "s" + x;
    }
}

export class One {
    v: string;
    constructor(x: number);
    constructor(x: string);
    constructor(x: number | string) {
        this.v = "u" + x;
    }

    m(x: number): string;
    m(x: string): string;
    m(x: number | string): string {
        return "m" + x;
    }
}
