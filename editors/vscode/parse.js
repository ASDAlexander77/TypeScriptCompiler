'use strict';

// Reads what `tslang --emit=check` prints. A message starts with
//   <file>:<line>:<column>: [fatal] error|warning|note|remark: <text>
// and goes on with the source line and a caret, which are skipped. <file> is "-" for the program
// read from stdin. A note belongs to the message before it. A message without a place
// ("error: ...", "tslang: error: ...") belongs to the file as a whole.

const LOCATED = /^(.*?):(\d+):(\d+):\s+(?:fatal\s+)?(error|warning|note|remark):\s+(.*)$/;
const UNLOCATED = /^(?:tslang(?:\.exe)?:\s+)?(?:fatal\s+)?(error|warning):\s+(.*)$/;

/**
 * @param {string} output everything the compiler wrote
 * @returns {{file: string|null, line: number, column: number, severity: string, message: string,
 *            notes: {file: string, line: number, column: number, message: string}[]}[]}
 *          line and column count from 1; file is null when the message names no place
 */
function parseCheckOutput(output) {
    const diagnostics = [];
    let last = null;
    for (const rawLine of output.split(/\r?\n/)) {
        const line = rawLine.trimEnd();
        if (!line) {
            continue;
        }

        const located = LOCATED.exec(line);
        if (located) {
            const [, file, lineText, columnText, severity, message] = located;
            const place = { file, line: Number(lineText), column: Number(columnText) };
            if (severity === 'note' || severity === 'remark') {
                if (last) {
                    last.notes.push({ ...place, message });
                }
                continue;
            }

            last = { ...place, severity, message, notes: [] };
            diagnostics.push(last);
            continue;
        }

        const unlocated = UNLOCATED.exec(line);
        if (unlocated) {
            last = { file: null, line: 1, column: 1, severity: unlocated[1], message: unlocated[2], notes: [] };
            diagnostics.push(last);
        }
    }

    return diagnostics;
}

module.exports = { parseCheckOutput };
