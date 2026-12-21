// queueMicrotask(f) (#2038): f runs when the code running now is done, before every timer - a microtask queued in a
// timer's callback before the next timer. Under -mm=own it runs at once, as a promise's callback does. It was "can't
// resolve name: queueMicrotask".
let order = "";

function note(s: string) {
    order += s + ";";
}

function main() {
    if (__MEMORY_MODEL__ == "own") {
        queueMicrotask(() => note("micro"));
        note("sync");
        assert(order == "micro;sync;", "own: at once");
        print("done.");
        return;
    }

    queueMicrotask(() => note("micro"));
    setTimeout(() => {
        note("timer");
        queueMicrotask(() => note("micro2"));
    }, 1);
    setTimeout(() => {
        assert(order == "sync;micro;timer;micro2;", "order");
        print("done.");
    }, 5);
    note("sync");
}
