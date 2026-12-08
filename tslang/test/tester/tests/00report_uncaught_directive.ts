// TSLANG_ISSUES 262: a program compiled with --emit=obj and linked by its user (link.exe with TypeScriptDefaultLib.lib
// and TypeScriptAsyncRuntime.lib, as CMake does) ended silently on an uncaught exception (0xC0000409): only tslang's
// own link pulled in the reporter, with -include:__tslang_report_uncaught. The object defining main asks for it
// itself (/INCLUDE, with /ALTERNATENAME to a stand-in for a link without the runtime).
function fail() {
    throw "boom: the message";
}

function main() {
    print("before");
    fail();
}
