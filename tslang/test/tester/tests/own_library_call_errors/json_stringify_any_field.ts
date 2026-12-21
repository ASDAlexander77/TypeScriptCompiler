function main() {
    const o: any = JSON.parse('{"a":1}');
    print(JSON.stringify({ v: o }));
}
