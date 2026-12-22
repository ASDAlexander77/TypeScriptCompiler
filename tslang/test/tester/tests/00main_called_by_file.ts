// a file whose top-level code calls main() itself runs it once: no second, automatic call (#1215)
let runs = 0;
let topRan = false;

function main() {
    assert(topRan, "the top-level code runs first");
    assert(runs == 0, "main runs once");
    runs++;
    print("done.");
}

topRan = true;
main();
