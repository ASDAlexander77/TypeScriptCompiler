#include "TypeScript/Config.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Defines.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Transforms/InliningUtils.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "mlir"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

//===----------------------------------------------------------------------===//
// TypeScript dialect.
//===----------------------------------------------------------------------===//
#include "TypeScript/TypeScriptOpsDialect.cpp.inc"

#ifndef DISABLE_CUSTOM_CLASSSTORAGESTORAGE
namespace mlir
{
namespace typescript
{    

FlatSymbolRefAttr ObjectStorageType::getName() const
{
    return getImpl()->name;
}

::llvm::ArrayRef<::mlir::typescript::FieldInfo> ObjectStorageType::getFields() const
{
    return getImpl()->fields;
}

LogicalResult ObjectStorageType::setFields(::llvm::ArrayRef<::mlir::typescript::FieldInfo> newFields)
{
    return Base::mutate(newFields);
}

// ClassStorage
FlatSymbolRefAttr ClassStorageType::getName() const
{
    return getImpl()->name;
}

::llvm::ArrayRef<::mlir::typescript::FieldInfo> ClassStorageType::getFields() const
{
    return getImpl()->fields;
}

LogicalResult ClassStorageType::setFields(::llvm::ArrayRef<::mlir::typescript::FieldInfo> newFields)
{
    return Base::mutate(newFields);
}

bool ClassStorageType::isCpp() const
{
    return getImpl()->cpp;
}

LogicalResult ClassStorageType::setCpp(bool cpp)
{
    return Base::mutate(cpp);
}

// RecursiveAlias
StringAttr RecursiveAliasType::getName() const
{
    return getImpl()->name;
}

::mlir::Type RecursiveAliasType::getBody() const
{
    return getImpl()->body;
}

LogicalResult RecursiveAliasType::setBody(::mlir::Type body)
{
    return Base::mutate(body);
}

// Array
::mlir::Type ArrayType::getElementType() const
{
    auto stored = getStoredElement();
    if (auto alias = dyn_cast<RecursiveAliasType>(stored))
    {
        if (auto body = alias.getBody())
        {
            return body;
        }
    }

    return stored;
}

::mlir::Type ArrayType::storedElementOf(::mlir::Type elementType)
{
    auto aliasOf = [&](::mlir::Type member) {
        auto arrayType = dyn_cast<ArrayType>(member);
        auto alias = arrayType ? dyn_cast<RecursiveAliasType>(arrayType.getStoredElement()) : RecursiveAliasType();
        if (!alias || alias.getBody() != elementType)
        {
            return RecursiveAliasType();
        }

        // (the box a tuple holds it in: the alias itself)
        auto name = alias.getName().getValue();
        return name.consume_back(RECURSIVE_ALIAS_BOX_SUFFIX)
            ? RecursiveAliasType::get(alias.getContext(), StringAttr::get(alias.getContext(), name)) : alias;
    };

    // `type Ast = number | [string, Ast[]]`: the elements of its tuple (#2223)
    auto aliasOfTuple = [&](::mlir::Type member) {
        if (auto tupleType = dyn_cast<TupleType>(member))
        {
            for (auto &field : tupleType.getFields())
            {
                if (auto alias = aliasOf(field.type))
                {
                    return alias;
                }
            }
        }

        return RecursiveAliasType();
    };

    // `type Fn = (xs: Fn[]) => number`: its parameters and what it returns
    auto aliasOfFunction = [&](::llvm::ArrayRef<::mlir::Type> inputs, ::llvm::ArrayRef<::mlir::Type> results) -> ::mlir::Type {
        for (auto types : {inputs, results})
        {
            for (auto type : types)
            {
                if (auto alias = aliasOf(type))
                {
                    return alias;
                }
            }
        }

        return elementType;
    };
    if (auto funcType = dyn_cast<FunctionType>(elementType))
    {
        return aliasOfFunction(funcType.getInputs(), funcType.getResults());
    }

    if (auto funcType = dyn_cast<HybridFunctionType>(elementType))
    {
        return aliasOfFunction(funcType.getInputs(), funcType.getResults());
    }

    if (auto unionType = dyn_cast<UnionType>(elementType))
    {
        for (auto member : unionType.getTypes())
        {
            if (auto alias = aliasOf(member))
            {
                return alias;
            }

            if (auto alias = aliasOfTuple(member))
            {
                return alias;
            }

            // (`type Val = number | ((args: Val[]) => Val)`, #3012)
            auto funcType = dyn_cast<FunctionType>(member);
            auto hybridType = dyn_cast<HybridFunctionType>(member);
            if (auto alias = funcType     ? aliasOfFunction(funcType.getInputs(), funcType.getResults())
                             : hybridType ? aliasOfFunction(hybridType.getInputs(), hybridType.getResults())
                                          : elementType;
                alias != elementType)
            {
                return alias;
            }
        }
    }
    else if (auto alias = aliasOf(elementType))
    {
        return alias;
    }
    else if (auto alias = aliasOfTuple(elementType))
    {
        return alias;
    }

    return elementType;
}

} // namespace typescript
} // namespace mlir
#endif

#define GET_TYPEDEF_CLASSES
#include "TypeScript/TypeScriptOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "TypeScript/TypeScriptOps.cpp.inc"

Type mlir_ts::ConstTupleType::parse(AsmParser &parser)
{
    SmallVector<FieldInfo, 4> parameters;
    if (parser.parseLess())
        return Type();
    while (mlir::succeeded(parser.parseOptionalLBrace()))
    {
        Attribute id;
        if (parser.parseAttribute(id))
            return Type();
        if (parser.parseComma())
            return Type();
        Type type;
        if (parser.parseType(type))
            return Type();
        if (parser.parseRBrace())
            return Type();
        parameters.push_back(FieldInfo{id, type, false, mlir_ts::AccessLevel::Public});
        if (parser.parseOptionalComma())
            break;
    }
    if (parser.parseGreater())
        return Type();
    return get(parser.getContext(), parameters);
}

void mlir_ts::ConstTupleType::print(AsmPrinter &printer) const
{
    printer << "<";
    for (size_t i = 0, e = getImpl()->fields.size(); i < e; i++)
    {
        const auto &field = getImpl()->fields[i];
        if (field.id)
        {
            printer << "{" << field.id << "," << field.type << "}";
        }
        else
        {
            printer << field.type;
        }

        if (i < getImpl()->fields.size() - 1)
            printer << ",";
    }
    printer << ">";
}

Type mlir_ts::TupleType::parse(AsmParser &parser)
{
    SmallVector<FieldInfo, 4> parameters;
    if (parser.parseLess())
        return Type();
    while (mlir::succeeded(parser.parseOptionalLBrace()))
    {
        Attribute id;
        if (parser.parseAttribute(id))
            return Type();
        if (parser.parseComma())
            return Type();
        Type type;
        if (parser.parseType(type))
            return Type();
        if (parser.parseRBrace())
            return Type();
        parameters.push_back(FieldInfo{id, type, false, mlir_ts::AccessLevel::Public});
        if (parser.parseOptionalComma())
            break;
    }
    if (parser.parseGreater())
        return Type();
    return get(parser.getContext(), parameters);
}

void mlir_ts::TupleType::print(AsmPrinter &printer) const
{
    printer << "<";
    for (size_t i = 0, e = getImpl()->fields.size(); i < e; i++)
    {
        const auto &field = getImpl()->fields[i];
        if (field.id)
        {
            printer << "{" << field.id << "," << field.type << "}";
        }
        else
        {
            printer << field.type;
        }

        if (i < getImpl()->fields.size() - 1)
            printer << ",";
    }
    printer << ">";
}

//===----------------------------------------------------------------------===//
// TypeScriptInlinerInterface
//===----------------------------------------------------------------------===//

/// This class defines the interface for handling inlining with TypeScript
/// operations.

struct TypeScriptInlinerInterface : public mlir::DialectInlinerInterface
{
    TypeScriptInlinerInterface(Dialect *dialect) : DialectInlinerInterface(dialect)
    {
    }

    //===--------------------------------------------------------------------===//
    // Analysis Hooks
    //===--------------------------------------------------------------------===//

    // more operations than a copy for each call is worth, what was inlined into it counted
    static bool isLongFunction(mlir_ts::FuncOp funcOp)
    {
        constexpr auto mostCopied = 400;
        auto count = 0;
        return funcOp.walk([&](mlir::Operation *) {
            return ++count > mostCopied ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
        }).wasInterrupted();
    }

    /// All call operations within TypeScript(but recursive) can be inlined.
    // TODO: find out how to prevent recursive calls in better way
    // TODO: something happening when inlining class methods
    bool isLegalToInline(mlir::Operation *call, mlir::Operation *callable, bool wouldBeCloned) const final
    {
        // an array's growth stays a call here, wherever it is: in what a @kernel (gpuLaunch) runs, directly or through
        // the functions it calls, it becomes a trap on the GPU (tslang/gpu.cpp), which the growth's allocation,
        // inlined, could not. It is the rare path of a write; LLVM's inliner still decides for the CPU's code
        // (the long part of the helper for a number of an `any`, castPrimitiveTypeFromAny: the short part that calls it
        // is what is inlined, by LLVM. Inlined into it here - as it was under own, #2502 - the helper is long again)
        if (auto callableFunc = dyn_cast<mlir_ts::FuncOp>(callable);
            callableFunc && callableFunc.getName().starts_with(".unbox") && callableFunc.getName().contains(UNBOX_REST_SUFFIX "<"))
        {
            return false;
        }

        if (auto callableFunc = dyn_cast<mlir_ts::FuncOp>(callable); callableFunc && (callableFunc.getName().starts_with(".array_grow.") ||
                             // (and what the GPU's copy drops the calls of, in a program with kernels:
                             // mlirGenArrayIndexCheck. Elsewhere inlined here, which a loop's vectorizing needs)
                             callableFunc->hasAttr(GPU_DROPS_CALLS_ATTR_NAME)))
        {
            return false;
        }

        // a copy of a long function for each call: functions that each call the one before twice doubled the code at every
        // level, 2^n of it (#2792). LLVM's inliner, which weighs what a copy costs, decides for these
        if (auto callableFunc = dyn_cast<mlir_ts::FuncOp>(callable); wouldBeCloned && callableFunc && isLongFunction(callableFunc))
        {
            return false;
        }

        LLVM_DEBUG(llvm::dbgs() << "!! Legal To Inline(call): TRUE = " << *call << "\n";);
        return true;
    }

    bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned, IRMapping &valueMapping) const final
    {
        if (auto funcOp = src->getParentOfType<mlir_ts::FuncOp>())
        {
            if (funcOp->getAttr("noinline"))
            {
                LLVM_DEBUG(llvm::dbgs() << "!! is Legal To Inline (region): FALSE" << funcOp << "\n";);
                return false;
            }
        }

        if (auto funcOp = src->getParentOfType<mlir_ts::FuncOp>())
        {
            auto condition = !(funcOp.getPersonality().has_value() && funcOp.getPersonality().value());
            LLVM_DEBUG(llvm::dbgs() << "!! is Legal To Inline (region): " << (condition ? "TRUE" : "FALSE") << " " << funcOp << " = "
                                    << "\n";);
            return condition;
        }

        return false;
    }

    /// here if we return false for any of op, then whole funcOp will not be inlined
    /// needed to decided if to allow inlining or not
    bool isLegalToInline(mlir::Operation *op, mlir::Region *region, bool, IRMapping &) const final
    {
        // auto condition = true;
        // ignore all functions until you find out how to resolve issue with recursive calls
        auto condition = !isa<mlir_ts::SymbolCallInternalOp>(op);

        // do not inline if func body has TryOp
        condition &= !isa<mlir_ts::TryOp>(op);
        condition &= !isa<mlir_ts::CatchOp>(op);
        condition &= !isa<mlir_ts::ThrowOp>(op);
        condition &= !isa<mlir_ts::LandingPadOp>(op);
        condition &= !isa<mlir_ts::BeginCatchOp>(op);
        condition &= !isa<mlir_ts::EndCatchOp>(op);

        LLVM_DEBUG(llvm::dbgs() << "!! is Legal To Inline (op): " << (condition ? "TRUE" : "FALSE") << " " << *op << " = "
                                << "\n";);

        return condition;
    }

    //===--------------------------------------------------------------------===//
    // Transformation Hooks
    //===--------------------------------------------------------------------===//

    virtual void handleTerminator(mlir::Operation *op, ValueRange valuesToRepl) const final
    {
        LLVM_DEBUG(llvm::dbgs() << "!! handleTerminator: " << *op << "\n";);

        // we need to handle it when inlining function
        // Only "ts.returnVal" needs to be handled here.
        if (auto returnOp = dyn_cast<mlir_ts::ReturnInternalOp>(op))
        {
            LLVM_DEBUG(llvm::dbgs() << "!! handleTerminator counts: Ret ops: " << returnOp.getNumOperands()
                                    << ", values to replace: " << valuesToRepl.size() << "\n";);
            // Replace the values directly with the return operands.
            if (returnOp.getNumOperands() == valuesToRepl.size())
            {
                for (const auto &it : llvm::enumerate(returnOp.getOperands()))
                {
                    valuesToRepl[it.index()].replaceAllUsesWith(it.value());
                }
            }
            else
            {
                OpBuilder builder(op);
                for (const auto &it : llvm::enumerate(valuesToRepl))
                {
                    auto undefVal = builder.create<mlir_ts::UndefOp>(op->getLoc(), it.value().getType());
                    valuesToRepl[it.index()].replaceAllUsesWith(undefVal);
                }
            }
        }
    }

    void handleTerminator(mlir::Operation *op, mlir::Block *newDest) const final
    {
        LLVM_DEBUG(llvm::dbgs() << "!! handleTerminator: " << *op << "\n"
                                << "!! Block: ";
                   newDest->dump(); llvm::dbgs() << "\n";);

        auto voidType = mlir_ts::VoidType::get(op->getContext());

        // remove all args with ts.Void
        for (unsigned int argIndex = 0; argIndex < newDest->getNumArguments(); argIndex++)
        {
            if (newDest->getArgument(argIndex).getType() == voidType)
            {
                newDest->eraseArgument(argIndex);
                argIndex--;
            }
        }

        // we need to handle it when inlining function
        // Only "ts.returnVal" needs to be handled here.
        if (auto returnOp = dyn_cast<mlir_ts::ReturnInternalOp>(op))
        {
            // Replace the values directly with the return operands.
            OpBuilder builder(op);
            builder.create<mlir::cf::BranchOp>(op->getLoc(), newDest, returnOp.getOperands());
            op->erase();
        }
    }

    /// The inliner has a fast path for a callee that is a single block: it hands the block's
    /// terminator to handleTerminator and then erases it outright, on the assumption that a
    /// terminator is return-like and its operands are all it had left to say. `ts.ThrowCall`
    /// is a terminator too, and erasing one deletes the throw - the caller then carries on as
    /// if the callee had returned, which is how a function whose whole body is `throw` came to
    /// inline down to nothing. Only a return survives that path, so send everything else down
    /// the multi-block one, which leaves the terminator where it is.
    bool allowSingleBlockOptimization(mlir::iterator_range<mlir::Region::iterator> inlinedBlocks) const final
    {
        if (!llvm::hasSingleElement(inlinedBlocks))
        {
            // the fast path is not taken anyway; the answer does not matter
            return true;
        }

        return isa<mlir_ts::ReturnInternalOp>(inlinedBlocks.begin()->getTerminator());
    }

    /// Attempts to materialize a conversion for a type mismatch between a call
    /// from this dialect, and a callable region. This method should generate an
    /// operation that takes 'input' as the only operand, and produces a single
    /// result of 'resultType'. If a conversion can not be generated, nullptr
    /// should be returned.
    mlir::Operation *materializeCallConversion(mlir::OpBuilder &builder, mlir::Value input, mlir::Type resultType,
                                               mlir::Location conversionLoc) const final
    {
        return builder.create<mlir_ts::CastOp>(conversionLoc, resultType, input);
    }
};

void mlir_ts::TypeScriptDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "TypeScript/TypeScriptOps.cpp.inc"
        >();
    addTypes<
#define GET_TYPEDEF_LIST
#include "TypeScript/TypeScriptOpsTypes.cpp.inc"
        >();
    addInterfaces<TypeScriptInlinerInterface>();
}

// The functions don't need to be in the header file, but need to be in the mlir
// namespace. Declare them here, then define them immediately below. Separating
// the declaration and definition adheres to the LLVM coding standards.
namespace mlir
{
namespace typescript
{
// FieldInfo is used as part of a parameter, so equality comparison is compulsory.
static bool operator==(const FieldInfo &a, const FieldInfo &b);
// FieldInfo is used as part of a parameter, so a hash will be computed.
static llvm::hash_code hash_value(const FieldInfo &fi);
} // namespace typescript
} // namespace mlir

// FieldInfo is used as part of a parameter, so equality comparison is
// compulsory.
static bool mlir_ts::operator==(const FieldInfo &a, const FieldInfo &b)
{
    return a.id == b.id && a.type == b.type && a.isRest == b.isRest && a.isAsserted == b.isAsserted;
}

// FieldInfo is used as part of a parameter, so a hash will be computed.
static llvm::hash_code mlir_ts::hash_value(const FieldInfo &fi)
{
    return llvm::hash_combine(fi.id, fi.type, fi.isRest, fi.isAsserted);
}
