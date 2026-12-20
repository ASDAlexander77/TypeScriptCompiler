// `this.constructor`, `x.constructor`: the object's actual class, as a value of its class's type (#1974: "Class member
// 'constructor' can't be found"). A static read through it is the actual class's, a static method call the actual
// class's override, `new` through it makes one of the actual class.
class Model {
    static table = "models";
    static plural() {
        return "many models";
    }

    describe() {
        return (this.constructor as typeof Model).table;
    }

    kind() {
        return this.constructor.name;
    }

    many() {
        const c = this.constructor as typeof Model;
        return c.plural();
    }

    another() {
        const c = this.constructor as typeof Model;
        return new c();
    }
}

class User extends Model {
    static table = "users";
    static plural() {
        return "many users";
    }
}

function main() {
    assert(new User().describe() == "users", "a static of the subclass");
    assert(new Model().describe() == "models", "of the class itself");
    assert(new User().kind() == "User", "its name");
    assert(new User().many() == "many users", "a static method's override");
    const m: Model = new User();
    assert(m.another() instanceof User, "new through it");
    assert((m.constructor as typeof Model).table == "users", "of a variable of the base's type");
    print("done.");
}
