#ifndef TYPESCRIPT_DIAGNOSTICCODE_H_
#define TYPESCRIPT_DIAGNOSTICCODE_H_

// The number of one of tslang's own errors or warnings, streamed first: emitError(location) << TSLANG_CODE(20001) << "...".
// The message then starts with "[tslang(20001)] ", which SourceMgrDiagnosticHandlerEx::emit moves to the end of its first
// line. The numbers are given by scripts/diagnostic_codes.py and listed in docs/diagnostic-codes.md.
#define TSLANG_CODE(n) "[tslang(" #n ")] "

#endif // TYPESCRIPT_DIAGNOSTICCODE_H_
