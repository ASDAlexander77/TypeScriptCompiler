interface IFace {
    print: () => void;
}

function main() {
    const withVal = {
        val: 5,
        print: function () { print("hello", this.val); assert(this.val == 5); }
    };
    const a: IFace = withVal;
    a.print();

    const m = a.print;
    m();

    const mt: () => void = a.print;
    mt();

    print("done.");
}