import { boxedName } from './names';

print("labels");

class Label {
    // (a warning: its type is any)
    public shown;

    constructor(value: string) {
        this.shown = value;
    }
}

export const label = `${new Label(boxedName(["one", "two"])).shown}`;
