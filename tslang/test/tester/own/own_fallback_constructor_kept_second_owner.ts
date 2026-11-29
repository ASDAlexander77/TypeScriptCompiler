// --own-fallback=count: an object a constructor keeps (`new Demo(ui)`, the signature pass reads `demo.ui` for `ui`
// after it, TSLANG 53), then given to a second constructor that keeps it too (`new UserInterface(ui)`), is counted,
// as rc counts it. It stayed "a value that borrows 'demo.ui' cannot be stored, returned or captured" even with the
// flag: the field read had no partner for the count (fieldReadPartner knew only `h.node = n`), so its group was
// refused (native_ts_graphics streamline_demo.ts).
class UIData {
    note: string = "";
    mode = 0;
}

class Demo {
    private ui: UIData;
    constructor(ui: UIData) {
        this.ui = ui;
    }
    get mode() {
        return this.ui.mode;
    }
}

class UserInterface {
    private ui: UIData;
    constructor(ui: UIData, rayTracing: boolean) {
        this.ui = ui;
    }
    get note() {
        return this.ui.note;
    }
}

class Junk {
    constructor(public s: string) {}
}

function churn() {
    const junk: Junk[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new Junk("j" + i));
    }
}

// the first owner goes before the second one reads it: a count too few frees the object with `demo`
function makeUi(): UserInterface {
    const uiData = new UIData();
    const demo = new Demo(uiData);
    uiData.note = "n" + 1;
    uiData.mode = 2;
    const gui = new UserInterface(uiData, true);
    uiData.mode = 3;
    print(demo.mode);
    return gui;
}

function main() {
    const gui = makeUi();
    churn();
    print(gui.note);
    print("done.");
}
