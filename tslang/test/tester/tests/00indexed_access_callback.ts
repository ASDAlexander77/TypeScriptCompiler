// the parameter of a callback is `E[K]`, and two keys of E have values with the same fields (#1758)
type Events = { login: { user: string }; logout: { user: string; at: number }; tick: { user: string } };

class Bus<E> {
    count = 0;

    on<K extends keyof E>(key: K, handler: (e: E[K]) => void) {
        this.count++;
    }

    call<K extends keyof E>(key: K, e: E[K], handler: (e: E[K]) => void) {
        handler(e);
    }
}

function on<K extends keyof Events>(key: K, handler: (e: Events[K]) => void) {
}

function main() {
    const bus = new Bus<Events>();
    bus.on("login", e => print("in", e.user));
    bus.on("logout", ({ user, at }) => print(user, at));
    on("tick", e => print(e.user));
    assert(bus.count == 2, "two handlers");

    let seen = "";
    bus.call("login", { user: "ann" }, e => {
        seen = e.user;
    });
    assert(seen == "ann", "called");
    print("done.");
}
