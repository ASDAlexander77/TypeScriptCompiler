// A name a class with a string indexer does not have is one of its entries, read and written through the indexer
// with a dot as with brackets (#1950: "can't resolve property/field/base 'y' of class 'Bag'").
class Bag {
    private keys: string[] = [];
    private values: string[] = [];

    [key: string]: string;

    private find(key: string) {
        for (let i = 0; i < this.keys.length; i++) {
            if (this.keys[i] == key) return i;
        }

        return -1;
    }

    get(key: string): string {
        const i = this.find(key);
        return i >= 0 ? this.values[i] : "";
    }

    set(key: string, value: string) {
        const i = this.find(key);
        if (i >= 0) {
            this.values[i] = value;
        } else {
            this.keys.push(key);
            this.values.push(value);
        }
    }

    fill() {
        this.x = "one";
    }
}

function main() {
    const b = new Bag();
    b.fill();
    b.y = "two";
    assert(b.x == "one" && b.y == "two", "dot");
    assert(b["x"] == "one", "bracket");
    b.y = "three";
    assert(b["y"] == "three", "written again");
    print("done.");
}
