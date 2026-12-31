// The result of `top` borrows `this`; the field it reads is replaced before it is returned: no caller would free it (#2873)
class N { v = 1; constructor() {} }
class Q {
    h: N | null = null;
    top(): N | null { return this.h; }
    take(): N | null { const h = this.top(); this.h = null; return h; }
}
function main() {
    const q = new Q();
    q.h = new N();
    const a = q.take();
    print(a ? a.v : 0);
}
