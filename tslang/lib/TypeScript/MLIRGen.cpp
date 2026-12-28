#include "MLIRGenImpl.h"

#include "TypeScript/ModuleNames.h"

#include "llvm/ADT/DenseMap.h"

#include <atomic>
#include <shared_mutex>


// TODO: optimize of amount of calls to detect return types and if it is was calculated before then do not run it all
// the time
//
// The options a module is compiled with, by its context: an op's verifier has only its context to go by.
// The JIT cache compiles several files at the same time, each in a context of its own and with
// options of its own, so one pointer for the process would give a file the options of another -
// options that may be gone by then.
static std::shared_mutex compileOptionsMutex;
static llvm::DenseMap<mlir::MLIRContext *, CompileOptions *> compileOptionsByContext;
static std::atomic<CompileOptions *> lastCompileOptions{nullptr};

CompileOptions &getCompileOptions(mlir::MLIRContext *context)
{
    {
        std::shared_lock<std::shared_mutex> lock(compileOptionsMutex);
        auto it = compileOptionsByContext.find(context);
        if (it != compileOptionsByContext.end())
        {
            return *it->second;
        }
    }

    return *lastCompileOptions.load();
}

void setCompileOptions(mlir::MLIRContext *context, CompileOptions &compileOptions)
{
    std::unique_lock<std::shared_mutex> lock(compileOptionsMutex);
    compileOptionsByContext[context] = &compileOptions;
    lastCompileOptions = &compileOptions;
}

SourceMgrDiagnosticHandlerEx::SourceMgrDiagnosticHandlerEx(llvm::SourceMgr &mgr, mlir::MLIRContext *ctx) : mlir::SourceMgrDiagnosticHandler(mgr, ctx)
{
    setHandler([this](mlir::Diagnostic &diag) { emit(diag); });
}

SourceMgrDiagnosticHandlerEx::SourceMgrDiagnosticHandlerEx(llvm::SourceMgr &mgr, mlir::MLIRContext *ctx, llvm::raw_ostream &os)
    : mlir::SourceMgrDiagnosticHandler(mgr, ctx, os)
{
    setHandler([this](mlir::Diagnostic &diag) { emit(diag); });
}

// A message of tslang's own starts with its number, "[tslang(N)] " (TSLANG_CODE, DiagnosticCode.h); a message made
// again from another one's text has more than one, and the last is the first message's. The number is shown at the
// end of the message's first line - "error: <text> [tslang(N)]" - so tools that look for "error: <text>" still find
// it, and the VS Code extension reads it as the message's code: tslang(N), not VS Code's own checker's ts(N).
static std::string withCodeAtEnd(llvm::StringRef text)
{
    static constexpr llvm::StringLiteral open = "[tslang(";
    std::string rest;
    llvm::StringRef code;
    while (text.starts_with(open))
    {
        auto close = text.find(")] ");
        if (close == llvm::StringRef::npos)
        {
            break;
        }

        auto digits = text.slice(open.size(), close);
        if (digits.empty() || !llvm::all_of(digits, llvm::isDigit))
        {
            break;
        }

        code = digits;
        text = text.drop_front(close + 3);
    }

    if (code.empty())
    {
        return text.str();
    }

    auto lineEnd = text.find('\n');
    auto firstLine = text.take_front(lineEnd).rtrim();
    rest = firstLine.str();
    rest += " [tslang(";
    rest += code.str();
    rest += ")]";
    if (lineEnd != llvm::StringRef::npos)
    {
        rest += text.drop_front(lineEnd).str();
    }

    return rest;
}

bool SaidDiagnostics::first(mlir::Diagnostic &diag)
{
    if (!diag.getLocation()->findInstanceOf<mlir::FileLineColLoc>())
    {
        return true;
    }

    std::string key;
    llvm::raw_string_ostream os(key);
    os << static_cast<int>(diag.getSeverity()) << " " << diag.getLocation() << " " << diag.str();
    for (auto &note : diag.getNotes())
    {
        os << "\n" << note.getLocation() << " " << note.str();
    }

    std::lock_guard<std::mutex> lock(mutex);
    return said.insert(key).second;
}

void SourceMgrDiagnosticHandlerEx::emit(mlir::Diagnostic &diag)
{
    if (said && !said->first(diag))
    {
        return;
    }

    // names as the program has them, not with their module (withoutModuleNames)
    auto text = diag.str();
    auto shown = withCodeAtEnd(::typescript::withoutModuleNames(text));
    auto anyNote = llvm::any_of(diag.getNotes(), [](auto &note) {
        auto noteText = note.str();
        return ::typescript::withoutModuleNames(noteText) != noteText;
    });
    if (shown == text && !anyNote)
    {
        emitDiagnostic(diag);
        return;
    }

    mlir::Diagnostic shownDiag(diag.getLocation(), diag.getSeverity());
    shownDiag << shown;
    for (auto &note : diag.getNotes())
    {
        shownDiag.attachNote(note.getLocation()) << ::typescript::withoutModuleNames(note.str());
    }

    emitDiagnostic(shownDiag);
}

namespace typescript
{
namespace mlirgen
{
void addImportedOwnObjectFactsTo(mlir::OpBuilder &builder, mlir::ModuleOp theModule, llvm::StringRef factsText);
}

::std::string moduleSymbolSuffix(llvm::StringRef filePath)
{
    return mlirgen::MLIRGenImpl::moduleSymbolSuffix(filePath);
}

void addImportedOwnFactsToModule(mlir::ModuleOp module, llvm::StringRef factsText)
{
    mlir::OpBuilder builder(module.getContext());
    builder.setInsertionPointToStart(module.getBody());
    mlirgen::addImportedOwnObjectFactsTo(builder, module, factsText);
}

::std::string dumpFromSource(const llvm::StringRef &fileName, const llvm::StringRef &source)
{
    auto showLineCharPos = false;

    Parser parser;
    auto sourceFile = parser.parseSourceFile(stows(static_cast<std::string>(fileName)),
                                             stows(static_cast<std::string>(source)), ScriptTarget::Latest);

    stringstream s;

    FuncT<> visitNode;
    ArrayFuncT<> visitArray;

    auto intent = 0;

    visitNode = [&](Node child) -> Node {
        for (auto i = 0; i < intent; i++)
        {
            s << "\t";
        }

        if (showLineCharPos)
        {
            auto posLineChar = parser.getLineAndCharacterOfPosition(sourceFile, child->pos);
            auto endLineChar = parser.getLineAndCharacterOfPosition(sourceFile, child->_end);

            s << S("Node: ") << parser.syntaxKindString(child).c_str() << S(" @ [ ") << child->pos << S("(")
              << posLineChar.line + 1 << S(":") << posLineChar.character + 1 << S(") - ") << child->_end << S("(")
              << endLineChar.line + 1 << S(":") << endLineChar.character << S(") ]") << std::endl;
        }
        else
        {
            s << S("Node: ") << parser.syntaxKindString(child).c_str() << S(" @ [ ") << child->pos << S(" - ")
              << child->_end << S(" ]") << std::endl;
        }

        intent++;
        ts::forEachChild(child, visitNode, visitArray);
        intent--;

        return undefined;
    };

    visitArray = [&](NodeArray<Node> array) -> Node {
        for (auto node : array)
        {
            visitNode(node);
        }

        return undefined;
    };

    auto result = forEachChild(sourceFile.as<Node>(), visitNode, visitArray);
    return convertWideToUTF8(s.str());
}

mlir::OwningOpRef<mlir::ModuleOp> mlirGenFromMainSource(const mlir::MLIRContext &context, const llvm::StringRef &fileName,
                                        const llvm::SourceMgr &sourceMgr, CompileOptions &compileOptions)
{
    auto path = llvm::sys::path::parent_path(fileName);
    mlirgen::MLIRGenImpl mlirGenImpl(context, fileName, path, sourceMgr, compileOptions);
    auto [sourceFile, includeFiles] = mlirGenImpl.loadMainSourceFile();
    if (!sourceFile)
    {
        // a referenced file is missing; the error is reported
        return nullptr;
    }

    auto module = mlirGenImpl.mlirGenSourceFile(sourceFile, includeFiles);
    mlirGenImpl.printStatsIfAsked();
    return module;
}

mlir::OwningOpRef<mlir::ModuleOp> mlirGenFromSource(const mlir::MLIRContext &context, SMLoc &smLoc, const llvm::StringRef &fileName,
                                        const llvm::SourceMgr &sourceMgr, CompileOptions &compileOptions)
{
    auto path = llvm::sys::path::parent_path(fileName);
    mlirgen::MLIRGenImpl mlirGenImpl(context, fileName, path, sourceMgr, compileOptions);
    auto [sourceFile, includeFiles] = mlirGenImpl.loadSourceFile(smLoc);
    if (!sourceFile)
    {
        // a referenced file is missing; the error is reported
        return nullptr;
    }

    auto module = mlirGenImpl.mlirGenSourceFile(sourceFile, includeFiles);
    mlirGenImpl.printStatsIfAsked();
    return module;
}

std::vector<std::string> directSourceImports(const mlir::MLIRContext &context, const llvm::StringRef &fileName,
                                             CompileOptions &compileOptions)
{
    auto fileOrErr = llvm::MemoryBuffer::getFile(fileName, /*IsText=*/true);
    if (!fileOrErr)
    {
        return {};
    }

    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(std::move(*fileOrErr), llvm::SMLoc());
    auto path = llvm::sys::path::parent_path(fileName);
    mlirgen::MLIRGenImpl mlirGenImpl(context, fileName, path, sourceMgr, compileOptions);
    return mlirGenImpl.directSourceImports();
}

} // namespace typescript
