import { Box, first } from './box';

print("names");

class Name {
    // (a warning: its type is any)
    public text;

    constructor(value: string) {
        this.text = value;
    }
}

export function boxedName(names: string[]): string {
    const name = new Name(new Box<string>(first<string>(names)).value);
    return `${name.text}`;
}
