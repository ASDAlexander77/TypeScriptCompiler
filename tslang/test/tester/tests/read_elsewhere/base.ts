export class Base {
    public a = 1;
}

export class Box<T> {
    constructor(public v: T) {
    }
}
