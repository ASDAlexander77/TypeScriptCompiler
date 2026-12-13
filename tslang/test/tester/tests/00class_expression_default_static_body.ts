// #1343: a class expression with a static method's body, a parameter's default value. Evaluated for the parameter's
// type in the scratch module, its vtable's and type's globals were taken as made, and the real ones never were:
// "'llvm.mlir.addressof' op must reference a global".

function callFunc(x = class { static func(): number { return 1; } }) {
    return x.func();
}

function callValue(x = class { static base = 40; static value(): number { return this.base + 2; } }) {
    return x.value();
}

function main() {
    assert(callFunc(class { static func(): number { return 9; } }) == 9, "a class given");
    assert(callFunc() == 1, "the default class");
    assert(callValue() == 42, "the default class's static field and method");
    print("done.");
}
