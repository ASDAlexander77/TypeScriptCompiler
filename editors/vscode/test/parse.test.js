'use strict';

// node editors/vscode/test/parse.test.js

const assert = require('assert');
const { parseCheckOutput } = require('../parse');

let failures = 0;
function test(name, body) {
    try {
        body();
        console.log(`ok   ${name}`);
    } catch (error) {
        failures++;
        console.log(`FAIL ${name}\n${error.stack}`);
    }
}

test('stdin error with source line and caret', () => {
    const out = "-:3:19: error: type '5' is not assignable to type 'string'\n  let a: string = 5;\n                  ^\n";
    assert.deepStrictEqual(parseCheckOutput(out), [
        { file: '-', line: 3, column: 19, severity: 'error', message: "type '5' is not assignable to type 'string'", notes: [] },
    ]);
});

test('Windows path with drive letter, CRLF', () => {
    const out = 'C:\\work\\m.ts:12:5: warning: unused value\r\n  x;\r\n  ^\r\n';
    const [d] = parseCheckOutput(out);
    assert.strictEqual(d.file, 'C:\\work\\m.ts');
    assert.strictEqual(d.line, 12);
    assert.strictEqual(d.column, 5);
    assert.strictEqual(d.severity, 'warning');
});

test('note attaches to the message before it', () => {
    const out = '-:4:3: error: use of moved value: a\n-:2:7: note: moved here\n-:6:1: error: second\n';
    const parsed = parseCheckOutput(out);
    assert.strictEqual(parsed.length, 2);
    assert.deepStrictEqual(parsed[0].notes, [{ file: '-', line: 2, column: 7, message: 'moved here' }]);
    assert.deepStrictEqual(parsed[1].notes, []);
});

test('fatal error counts as an error', () => {
    const [d] = parseCheckOutput("-:1:1: fatal error: can't open 'x'\n");
    assert.strictEqual(d.severity, 'error');
    assert.strictEqual(d.message, "can't open 'x'");
});

test('message with no place belongs to the file', () => {
    const parsed = parseCheckOutput("tslang: error: -p: no project file 'a/tsconfig.json'\n");
    assert.deepStrictEqual(parsed, [
        { file: null, line: 1, column: 1, severity: 'error', message: "-p: no project file 'a/tsconfig.json'", notes: [] },
    ]);
});

test('message text containing colons and numbers', () => {
    const [d] = parseCheckOutput("-:7:9: error: type 'a:1:2' is not assignable to type 'b'\n");
    assert.strictEqual(d.line, 7);
    assert.strictEqual(d.column, 9);
    assert.strictEqual(d.message, "type 'a:1:2' is not assignable to type 'b'");
});

test('nothing printed means nothing found', () => {
    assert.deepStrictEqual(parseCheckOutput(''), []);
});

if (failures) {
    console.log(`${failures} failed`);
    process.exit(1);
}
