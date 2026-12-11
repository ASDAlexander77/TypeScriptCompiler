// main called only inside a function, which may never run, still gets the automatic call (#1215)
let runs = 0;
let topRan = false;

function main() {
    assert(topRan, "the top-level code runs first");
    assert(runs == 0, "main runs once");
    runs++;
    print("done.");
}

function rerun() {
    main();
}

topRan = true;
