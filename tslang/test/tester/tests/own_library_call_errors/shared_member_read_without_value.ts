class C { s = "c"; }
function main() {
    const x = new Shared<C>(new C());
    print(x.s);
}
