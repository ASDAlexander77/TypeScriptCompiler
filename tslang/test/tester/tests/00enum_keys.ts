// #1560: the keys, values and entries of an enum, in JavaScript's order
enum Dir { Up, Down }

enum Level { Low = 10, High = 2, Below = -1 }

enum Color { Red = "r", Blue = "b" }

function main() {
    const dirs = Object.keys(Dir);
    assert(dirs.length == 4 && dirs[0] == "0" && dirs[1] == "1" && dirs[2] == "Up" && dirs[3] == "Down", "numbers first");

    const levels = Object.keys(Level);
    assert(levels.length == 6 && levels[0] == "2" && levels[1] == "10" && levels[2] == "Low" && levels[3] == "High"
        && levels[4] == "Below" && levels[5] == "-1", "ascending, then as declared");

    const colors = Object.keys(Color);
    assert(colors.length == 2 && colors[0] == "Red" && colors[1] == "Blue", "a string enum has no numbers");

    const values = Object.values(Color);
    assert(values.length == 2 && values[0] == "r" && values[1] == "b", "values");
    assert(Object.values(Dir).length == 4, "values of both kinds");

    let text = "";
    for (const [k, v] of Object.entries(Color)) text += k + "=" + v + ";";
    assert(text == "Red=r;Blue=b;", "entries");

    print("done.");
}
