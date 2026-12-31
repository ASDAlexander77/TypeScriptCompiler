#ifndef MLIR_DIAGNOSTIC_HELPER_H_
#define MLIR_DIAGNOSTIC_HELPER_H_

#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <mutex>

// The messages printed for a program whose files are compiled each by itself, some at the same time (the JIT cache):
// a file two of them read has its errors found by each, and they are said once (#2646)
class SaidDiagnostics
{
    std::mutex mutex;
    llvm::StringSet<> said;

public:
    // true the first time; one that names no place in a file is said each time
    bool first(mlir::Diagnostic &diag);
};

class SourceMgrDiagnosticHandlerEx : public mlir::SourceMgrDiagnosticHandler
{
public:
    SourceMgrDiagnosticHandlerEx(llvm::SourceMgr &mgr, mlir::MLIRContext *ctx);
    // ...printing to `os`
    SourceMgrDiagnosticHandlerEx(llvm::SourceMgr &mgr, mlir::MLIRContext *ctx, llvm::raw_ostream &os);
    void emit(mlir::Diagnostic &diag);

    // not null: the messages are kept here, for a file that may be generated again (mlirGenOfSource)
    mlir::SmallVector<mlir::Diagnostic> *held = nullptr;

    // not null: a message it has is not printed again
    std::shared_ptr<SaidDiagnostics> said;
};

void printDiagnostics(SourceMgrDiagnosticHandlerEx &, mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> &, bool);
void printLocation(llvm::raw_ostream &, mlir::Location, llvm::StringRef, bool suppressSeparator = false);

#endif // MLIR_DIAGNOSTIC_HELPER_H_
