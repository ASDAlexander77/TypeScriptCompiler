// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_borrowed_result_holder_stored:
// `texture` borrows the result of `Chain.texture`, and the store into `this.chain` releases the Chain holding it.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

@final
class Tex {
    constructor(public id: int) {}
}
@final
class Chain {
    private textures: Tex[] = [new Tex(1), new Tex(2)];
    @lends("this")
    texture(i: int): Tex {
        return this.textures[i];
    }
}
@final
class App {
    private chain = new Chain();
    frame(): int {
        const texture = this.chain.texture(1);
        this.chain = new Chain();
        churn();
        return texture.id + this.chain.texture(0).id;
    }
}
function main() {
    let t: int = 0;
    for (let i: int = 0; i < 1000; i++) t += new App().frame();
    const a = new App();
    print(a.frame(), a.frame(), t);
}
