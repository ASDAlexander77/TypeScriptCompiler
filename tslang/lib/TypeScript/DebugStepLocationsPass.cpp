#include "mlir/Pass/Pass.h"

#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Pass/ModulePass.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Triple.h"

#define DEBUG_TYPE "pass"

using namespace ::typescript;
namespace mlir_ts = mlir::typescript;

namespace
{

// A statement of the source as MLIRGen recorded it (DEBUG_STATEMENTS_ATTR_NAME): where it starts,
// where it ends (exclusive), and the statement around it.
struct StatementRange
{
    int32_t line;
    int32_t column;
    int32_t endLine;
    int32_t endColumn;
    // a function's body: what is in it and in no statement keeps its own line
    bool barrier;
    int parent;

    bool startsAtOrBefore(int32_t l, int32_t c) const
    {
        return line < l || (line == l && column <= c);
    }

    bool contains(int32_t l, int32_t c) const
    {
        return startsAtOrBefore(l, c) && (l < endLine || (l == endLine && c < endColumn));
    }
};

// The statements of one file, sorted by where they start, each knowing the one around it: the
// statement a place is in is found from the last one starting before it, walking out.
class FileStatements
{
    llvm::SmallVector<StatementRange> ranges;

  public:
    void add(int32_t line, int32_t column, int32_t endLine, int32_t endColumn, bool barrier)
    {
        ranges.push_back({line, column, endLine, endColumn, barrier, -1});
    }

    void index()
    {
        // an outer statement before the ones it holds: by start, and the longer first at one start
        llvm::sort(ranges, [](const StatementRange &a, const StatementRange &b) {
            if (a.line != b.line)
                return a.line < b.line;
            if (a.column != b.column)
                return a.column < b.column;
            return a.endLine != b.endLine ? a.endLine > b.endLine : a.endColumn > b.endColumn;
        });

        llvm::SmallVector<int> open;
        for (int i = 0, e = ranges.size(); i < e; i++)
        {
            while (!open.empty() && !ranges[open.back()].contains(ranges[i].line, ranges[i].column))
            {
                open.pop_back();
            }

            ranges[i].parent = open.empty() ? -1 : open.back();
            open.push_back(i);
        }
    }

    const StatementRange *find(int32_t line, int32_t column) const
    {
        auto it = llvm::upper_bound(ranges, std::make_pair(line, column),
                                    [](std::pair<int32_t, int32_t> place, const StatementRange &range) {
                                        return place.first < range.line ||
                                               (place.first == range.line && place.second < range.column);
                                    });
        for (int i = (int)(it - ranges.begin()) - 1; i >= 0; i = ranges[i].parent)
        {
            if (ranges[i].contains(line, column))
            {
                return &ranges[i];
            }
        }

        return nullptr;
    }
};

// Under --di, after LowerToLLVM and ahead of DIScopeForLLVMFuncOpPass: the locations the line
// table is made from, cut down to what a debugger should stop at.
//
// MLIRGen gives every op the place of the expression it was made for. Turned into a line table
// as it is, a debugger stops at each of them - the Visual Studio debugger (and VS Code's cppvsdbg)
// at every column of a line, so `return Math.sqrt(this.x * this.x + this.y * this.y)` took a dozen
// steps - goes back and forth over a statement written on several lines, steps into compiler
// glue (a class's `.new`, a cast's thunk, the reference counting routines) shown at the user line
// it was made for, and goes back to a variable's declaration to release it at the end of a scope.
//
// - In a function of the program, an op's place becomes the start of the innermost statement it
//   is in: one stop for each statement, and the column only where the debugger handles columns
//   (not with CodeView: the Microsoft debuggers want an end column, which is never there - clang
//   leaves columns out for CodeView too).
//   A function's body is a barrier: what is in it and in no statement of its own (its closing
//   brace) keeps its line, not that of the statement the function is written in (a callback).
// - Ops of no statement that are before the function (what a class's parameter properties make,
//   at the start of the file) get line 0, and so does code that goes back, in the same block, to a
//   line already stopped at (releasing a variable at the end of its scope, at its declaration),
//   and a call into compiler glue at such a line: no stop of their own - CodeView adds no row for
//   them, so they belong to the row before; DWARF debuggers skip line 0.
// - A function with no statement of the program in it - compiler glue: a thunk, a class's `.new`,
//   `.instanceOf`, a routine the lowering made - gets line 0 for all its ops: a function with no
//   source, which a debugger steps over.
// - Without --opt, a call is no inlining: `callsite(a at b)` on it (which the debugger showed as an
//   inline frame of the function inside itself) becomes `b`.
class DebugStepLocationsPass : public mlir::PassWrapper<DebugStepLocationsPass, ModulePass>
{
    bool codeView;
    bool optimized;

    llvm::StringMap<FileStatements> statements;
    llvm::DenseSet<mlir::Operation *> hiddenFunctions;
    llvm::DenseSet<mlir::StringAttr> hiddenNames;

  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DebugStepLocationsPass)

    DebugStepLocationsPass(bool codeView, bool optimized) : codeView(codeView), optimized(optimized)
    {
    }

    void runOnModule() override
    {
        auto module = getModule();
        loadStatements(module);

        module.walk([&](mlir::LLVM::LLVMFuncOp funcOp) {
            if (!funcOp.isExternal() && isHidden(funcOp))
            {
                hiddenFunctions.insert(funcOp);
                hiddenNames.insert(funcOp.getSymNameAttr());
            }
        });

        module.walk([&](mlir::LLVM::LLVMFuncOp funcOp) {
            if (funcOp.isExternal())
            {
                return;
            }

            if (hiddenFunctions.contains(funcOp))
            {
                hideFunction(funcOp);
            }
            else
            {
                stepByStatement(funcOp);
            }
        });
    }

  private:
    void loadStatements(mlir::ModuleOp module)
    {
        auto table = module->getAttrOfType<mlir::DictionaryAttr>(DEBUG_STATEMENTS_ATTR_NAME);
        if (!table)
        {
            return;
        }

        for (auto entry : table)
        {
            auto values = mlir::dyn_cast<mlir::DenseI32ArrayAttr>(entry.getValue());
            if (!values)
            {
                continue;
            }

            auto &file = statements[entry.getName().getValue()];
            auto data = values.asArrayRef();
            for (size_t i = 0; i + 4 < data.size(); i += 5)
            {
                file.add(data[i], data[i + 1], data[i + 2], data[i + 3], data[i + 4] != 0);
            }

            file.index();
        }

        // what it was kept for is done: the module goes on without it
        module->removeAttr(DEBUG_STATEMENTS_ATTR_NAME);
    }

    const StatementRange *statementAt(mlir::FileLineColLoc fileLoc) const
    {
        auto it = statements.find(fileLoc.getFilename().getValue());
        if (it == statements.end())
        {
            return nullptr;
        }

        return it->second.find(fileLoc.getLine(), fileLoc.getColumn());
    }

    // the place the debugger shows for a location: what DIScopeForLLVMFuncOpPass and the
    // translation take from it
    static mlir::FileLineColLoc fileLocOf(mlir::Location loc)
    {
        if (auto fileLoc = mlir::dyn_cast<mlir::FileLineColLoc>(loc))
        {
            return fileLoc;
        }

        if (auto nameLoc = mlir::dyn_cast<mlir::NameLoc>(loc))
        {
            return fileLocOf(nameLoc.getChildLoc());
        }

        if (auto opaqueLoc = mlir::dyn_cast<mlir::OpaqueLoc>(loc))
        {
            return fileLocOf(opaqueLoc.getFallbackLocation());
        }

        if (auto fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(loc))
        {
            for (auto nested : fusedLoc.getLocations())
            {
                if (auto fileLoc = fileLocOf(nested))
                {
                    return fileLoc;
                }
            }
        }

        if (auto callSiteLoc = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
        {
            return fileLocOf(callSiteLoc.getCallee());
        }

        return mlir::FileLineColLoc();
    }

    static mlir::LLVM::DISubprogramAttr subprogramOf(mlir::LLVM::LLVMFuncOp funcOp)
    {
        if (auto fused = funcOp->getLoc()->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DISubprogramAttr>>())
        {
            return fused.getMetadata();
        }

        return {};
    }

    bool isHidden(mlir::LLVM::LLVMFuncOp funcOp)
    {
        auto subprogram = subprogramOf(funcOp);
        if (!subprogram)
        {
            // made after MLIRGen: a routine of the lowering
            return true;
        }

        // a thunk MLIRGen made (MLIRDebugInfoHelper::getSubprogram's `glue`)
        if (bitEnumContainsAll(subprogram.getSubprogramFlags(), mlir::LLVM::DISubprogramFlags::LocalToUnit))
        {
            return true;
        }

        auto result = funcOp->walk([&](mlir::Operation *op) {
            if (auto fileLoc = fileLocOf(op->getLoc()))
            {
                auto *statement = statementAt(fileLoc);
                if (statement && !statement->barrier)
                {
                    return mlir::WalkResult::interrupt();
                }
            }

            return mlir::WalkResult::advance();
        });

        return !result.wasInterrupted();
    }

    // Replaces each file:line:column in a location, keeping what is around it (the scopes MLIRGen
    // fused in, the names).
    static mlir::Location rewrite(mlir::Location loc, llvm::function_ref<mlir::Location(mlir::FileLineColLoc)> fn,
                                  bool collapseCallSites)
    {
        if (auto fileLoc = mlir::dyn_cast<mlir::FileLineColLoc>(loc))
        {
            return fn(fileLoc);
        }

        if (auto nameLoc = mlir::dyn_cast<mlir::NameLoc>(loc))
        {
            auto child = rewrite(nameLoc.getChildLoc(), fn, collapseCallSites);
            return child == nameLoc.getChildLoc() ? loc : mlir::NameLoc::get(nameLoc.getName(), child);
        }

        if (auto opaqueLoc = mlir::dyn_cast<mlir::OpaqueLoc>(loc))
        {
            auto fallback = rewrite(opaqueLoc.getFallbackLocation(), fn, collapseCallSites);
            return fallback == opaqueLoc.getFallbackLocation()
                       ? loc
                       : mlir::OpaqueLoc::get(opaqueLoc.getUnderlyingLocation(), opaqueLoc.getUnderlyingTypeID(),
                                              fallback);
        }

        if (auto fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(loc))
        {
            llvm::SmallVector<mlir::Location> nested;
            auto changed = false;
            for (auto inner : fusedLoc.getLocations())
            {
                nested.push_back(rewrite(inner, fn, collapseCallSites));
                changed |= nested.back() != inner;
            }

            // FusedLoc::get folds a fused location of one with no metadata into it: kept as built
            return changed ? mlir::Location(mlir::FusedLoc::get(loc.getContext(), nested, fusedLoc.getMetadata()))
                           : loc;
        }

        if (auto callSiteLoc = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
        {
            if (collapseCallSites)
            {
                return rewrite(callSiteLoc.getCaller(), fn, collapseCallSites);
            }

            auto callee = rewrite(callSiteLoc.getCallee(), fn, collapseCallSites);
            auto caller = rewrite(callSiteLoc.getCaller(), fn, collapseCallSites);
            return callee == callSiteLoc.getCallee() && caller == callSiteLoc.getCaller()
                       ? loc
                       : mlir::Location(mlir::CallSiteLoc::get(callee, caller));
        }

        return loc;
    }

    static void forEachLocated(mlir::LLVM::LLVMFuncOp funcOp, llvm::function_ref<void(mlir::Operation *)> onOp,
                               llvm::function_ref<void(mlir::BlockArgument)> onArg)
    {
        funcOp->walk([&](mlir::Block *block) {
            for (auto arg : block->getArguments())
            {
                onArg(arg);
            }
        });

        funcOp->walk([&](mlir::Operation *op) {
            if (op != funcOp)
            {
                onOp(op);
            }
        });
    }

    // A function of no source: every op of it at line 0 of its file, in no scope but the
    // function's own. A call in it still needs a location, and the function keeps its subprogram
    // (or gets one from DIScopeForLLVMFuncOpPass); with no line in it, CodeView gives it no line
    // table and DWARF debuggers skip line 0 - a function a debugger steps over.
    void hideFunction(mlir::LLVM::LLVMFuncOp funcOp)
    {
        auto *context = funcOp.getContext();
        auto subprogram = subprogramOf(funcOp);
        auto funcFileLoc = fileLocOf(funcOp->getLoc());

        mlir::StringAttr fileName;
        if (funcFileLoc)
        {
            fileName = funcFileLoc.getFilename();
        }
        else if (subprogram && subprogram.getFile())
        {
            llvm::SmallString<256> path(subprogram.getFile().getDirectory().getValue());
            llvm::sys::path::append(path, subprogram.getFile().getName().getValue());
            fileName = mlir::StringAttr::get(context, path);
        }
        else if (auto unit = getModule()->getLoc()->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DICompileUnitAttr>>())
        {
            if (auto file = unit.getMetadata().getFile())
            {
                llvm::SmallString<256> path(file.getDirectory().getValue());
                llvm::sys::path::append(path, file.getName().getValue());
                fileName = mlir::StringAttr::get(context, path);
            }
        }

        if (!fileName)
        {
            return;
        }

        // its variables are no one's to watch, and they are in the scope of the subprogram it
        // had before
        llvm::SmallVector<mlir::Operation *> debugOps;
        funcOp->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir::LLVM::DbgDeclareOp, mlir::LLVM::DbgValueOp, mlir::LLVM::DbgLabelOp>(op))
            {
                debugOps.push_back(op);
            }
        });
        for (auto *op : debugOps)
        {
            op->erase();
        }

        auto noLine = mlir::FileLineColLoc::get(fileName, 0, 0);
        forEachLocated(funcOp, [&](mlir::Operation *op) { op->setLoc(noLine); },
                       [&](mlir::BlockArgument arg) { arg.setLoc(noLine); });

        // nor the function's own line: CodeView gives a function with a prologue a row at its subprogram's
        // scope line, where a step into it stopped (a class's `.new` at the class, a helper in `<tslang>`)
        auto funcLoc = withoutLine(funcOp->getLoc());
        if (subprogram && (subprogram.getLine() != 0 || subprogram.getScopeLine() != 0))
        {
            auto noLineSubprogram = mlir::LLVM::DISubprogramAttr::get(
                context, mlir::DistinctAttr::create(mlir::UnitAttr::get(context)), subprogram.getCompileUnit(),
                subprogram.getScope(), subprogram.getName(), subprogram.getLinkageName(), subprogram.getFile(),
                /*line=*/0, /*scopeLine=*/0, subprogram.getSubprogramFlags(), subprogram.getType(),
                subprogram.getRetainedNodes(), subprogram.getAnnotations());

            mlir::AttrTypeReplacer replacer;
            replacer.addReplacement([&](mlir::LLVM::DISubprogramAttr attr) -> std::optional<mlir::Attribute> {
                return attr == subprogram ? std::optional<mlir::Attribute>(noLineSubprogram) : std::nullopt;
            });
            funcLoc = mlir::cast<mlir::LocationAttr>(replacer.replace(funcLoc));
        }
        else if (!subprogram)
        {
            // a routine of the lowering: DIScopeForLLVMFuncOpPass would give it one at line 1 of the program
            if (auto unit =
                    getModule()->getLoc()->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DICompileUnitAttr>>())
            {
                auto compileUnit = unit.getMetadata();
                auto type = mlir::LLVM::DISubroutineTypeAttr::get(context, llvm::dwarf::DW_CC_normal, {});
                llvm::SmallVector<mlir::Attribute> retainedNodes;
                llvm::SmallVector<mlir::LLVM::DINodeAttr> annotations;
                auto noLineSubprogram = mlir::LLVM::DISubprogramAttr::get(
                    context, mlir::DistinctAttr::create(mlir::UnitAttr::get(context)), compileUnit,
                    mlir::LLVM::DIScopeAttr(compileUnit), funcOp.getSymNameAttr(), funcOp.getSymNameAttr(),
                    compileUnit.getFile(),
                    /*line=*/0, /*scopeLine=*/0,
                    mlir::LLVM::DISubprogramFlags::Definition | mlir::LLVM::DISubprogramFlags::LocalToUnit, type,
                    retainedNodes, annotations);
                funcLoc = mlir::FusedLoc::get(context, {noLine}, noLineSubprogram);
            }
        }

        funcOp->setLoc(funcLoc);
    }

    // the line a location is shown at, 0 for none
    static unsigned lineOf(mlir::Location loc)
    {
        auto fileLoc = fileLocOf(loc);
        return fileLoc ? fileLoc.getLine() : 0;
    }

    static mlir::Location withoutLine(mlir::Location loc)
    {
        return rewrite(
            loc,
            [](mlir::FileLineColLoc fileLoc) -> mlir::Location {
                return mlir::FileLineColLoc::get(fileLoc.getFilename(), 0, 0);
            },
            /*collapseCallSites=*/false);
    }

    bool callsHiddenFunction(mlir::Operation *op)
    {
        if (auto callOp = mlir::dyn_cast<mlir::LLVM::CallOp>(op))
        {
            if (auto callee = callOp.getCalleeAttr())
            {
                return hiddenNames.contains(callee.getAttr());
            }
        }
        else if (auto invokeOp = mlir::dyn_cast<mlir::LLVM::InvokeOp>(op))
        {
            if (auto callee = invokeOp.getCalleeAttr())
            {
                return hiddenNames.contains(callee.getAttr());
            }
        }

        return false;
    }

    void stepByStatement(mlir::LLVM::LLVMFuncOp funcOp)
    {
        auto subprogram = subprogramOf(funcOp);
        auto functionLine = subprogram ? subprogram.getLine() : 0;
        auto functionFile = fileLocOf(funcOp->getLoc());

        auto toStatement = [&](mlir::FileLineColLoc fileLoc) -> mlir::Location {
            // the compiler's own TypeScript: no line of a file a debugger could show
            if (fileLoc.getFilename().getValue() == HELPER_SOURCE_FILE_NAME)
            {
                return mlir::FileLineColLoc::get(fileLoc.getFilename(), 0, 0);
            }

            if (auto *statement = statementAt(fileLoc))
            {
                if (!statement->barrier)
                {
                    return mlir::FileLineColLoc::get(fileLoc.getFilename(), statement->line,
                                                     codeView ? 0 : statement->column);
                }

                // in a function's body and in no statement of it (its closing brace): where it is
                return codeView && fileLoc.getColumn() != 0
                           ? mlir::FileLineColLoc::get(fileLoc.getFilename(), fileLoc.getLine(), 0)
                           : mlir::Location(fileLoc);
            }

            // no statement, and before the function: what the compiler made for it at no place of
            // its own (a class's parameter properties at the start of the file)
            if (functionFile && fileLoc.getFilename() == functionFile.getFilename() &&
                fileLoc.getLine() < functionLine)
            {
                return mlir::FileLineColLoc::get(fileLoc.getFilename(), 0, 0);
            }

            return codeView && fileLoc.getColumn() != 0
                       ? mlir::FileLineColLoc::get(fileLoc.getFilename(), fileLoc.getLine(), 0)
                       : mlir::Location(fileLoc);
        };

        // what passes after this one add at the function's own place (the collector started at the
        // start of `main`): no column there either
        if (codeView)
        {
            auto funcLoc = funcOp->getLoc();
            auto withoutColumn = rewrite(
                funcLoc,
                [](mlir::FileLineColLoc fileLoc) -> mlir::Location {
                    return fileLoc.getColumn() == 0
                               ? mlir::Location(fileLoc)
                               : mlir::FileLineColLoc::get(fileLoc.getFilename(), fileLoc.getLine(), 0);
                },
                /*collapseCallSites=*/false);
            if (withoutColumn != funcLoc)
            {
                funcOp->setLoc(withoutColumn);
            }
        }

        forEachLocated(
            funcOp,
            [&](mlir::Operation *op) {
                auto loc = op->getLoc();
                auto stepped = rewrite(loc, toStatement, /*collapseCallSites=*/!optimized);
                if (stepped != loc)
                {
                    op->setLoc(stepped);
                }
            },
            [&](mlir::BlockArgument arg) {
                auto loc = arg.getLoc();
                auto stepped = rewrite(loc, toStatement, /*collapseCallSites=*/!optimized);
                if (stepped != loc)
                {
                    arg.setLoc(stepped);
                }
            });

        // In straight-line code, no going back to a line already stopped at: what comes after a
        // later statement in the same block and is placed at an earlier one (a variable released
        // at the end of its scope, at its declaration) is part of the row before, and so is a call
        // into compiler glue placed at such a line (a release routine at the end of the function).
        // A line not stopped at yet keeps its row: a constructor runs its fields' initializers,
        // written after it, before its own statements.
        // (the function's own line is where it is entered: what is put there later - a closure
        // released at the way out - goes back too)
        llvm::DenseSet<unsigned> stoppedAt;
        if (functionLine)
        {
            stoppedAt.insert(functionLine);
        }

        funcOp->walk([&](mlir::Block *block) {
            unsigned furthest = 0;
            llvm::DenseSet<mlir::Value> constants;
            for (auto &op : *block)
            {
                // no code of their own where they are: the frame's slots (made at the start of the
                // function, at their variables' declarations), what the debugger is told about
                // variables, and constants - with what is computed from constants alone (a string's
                // address: a constant expression, hoisted to the start of the function)
                if (mlir::isa<mlir::LLVM::AllocaOp, mlir::LLVM::DbgDeclareOp, mlir::LLVM::DbgValueOp,
                              mlir::LLVM::DbgLabelOp>(op))
                {
                    continue;
                }

                if (op.getNumRegions() == 0 && op.getNumResults() > 0 && mlir::isMemoryEffectFree(&op) &&
                    llvm::all_of(op.getOperands(), [&](mlir::Value operand) { return constants.contains(operand); }))
                {
                    for (auto result : op.getResults())
                    {
                        constants.insert(result);
                    }

                    continue;
                }

                // inlined from another function (--opt): its lines are that function's
                if (op.getLoc()->findInstanceOf<mlir::CallSiteLoc>())
                {
                    continue;
                }

                auto line = lineOf(op.getLoc());
                if (line == 0)
                {
                    continue;
                }

                auto sameFile = !functionFile || fileLocOf(op.getLoc()).getFilename() == functionFile.getFilename();
                if (!sameFile)
                {
                    continue;
                }

                if (stoppedAt.contains(line) && (line < furthest || callsHiddenFunction(&op)))
                {
                    op.setLoc(withoutLine(op.getLoc()));
                    continue;
                }

                stoppedAt.insert(line);
                furthest = std::max(furthest, line);
            }
        });
    }
};
} // end anonymous namespace

#undef DEBUG_TYPE

std::unique_ptr<mlir::Pass> mlir_ts::createDebugStepLocationsPass(const CompileOptions &compileOptions,
                                                                  bool optimized)
{
    auto codeView = !compileOptions.lldbDebugInfo &&
                    llvm::Triple(compileOptions.moduleTargetTriple).isKnownWindowsMSVCEnvironment();
    return std::make_unique<DebugStepLocationsPass>(codeView, optimized);
}
