// a ': this' method returning another ': this' method's call on this (-mm=own: 20851, #2084)
class Builder {
    protected text = "";
    add(p: string): this {
        this.text = this.text + p + " ";
        return this;
    }
    build() {
        return this.text;
    }
}

class HtmlBuilder extends Builder {
    bold(p: string): this {
        return this.add("<b>" + p + "</b>");
    }
    twice(p: string): this {
        return this.bold(p).add(p);
    }
}

function main() {
    assert(new HtmlBuilder().add("hi").bold("there").build() == "hi <b>there</b> ", "chained to the base");
    assert(new HtmlBuilder().twice("x").build() == "<b>x</b> x ", "chained twice");
    print("done.");
}
