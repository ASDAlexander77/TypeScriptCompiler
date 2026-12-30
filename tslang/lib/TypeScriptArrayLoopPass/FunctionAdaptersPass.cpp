#include "TypeScript/Pass/FunctionAdaptersPass.h"

#include "TypeScript/Defines.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;

namespace
{

// what `Entry::kind` says (FunctionAdapters.inc has the same layout)
enum AdapterKind
{
    // calls `callee` with the same `this`
    CallsCallee = 0,
    // its `this` is a box that holds the function value: a pointer to code alone
    HoldsPlain = 1,
    // ...with a `this`
    HoldsWithThis = 2
};

class Builder
{
  public:
    explicit Builder(Module &module)
        : module(module), context(module.getContext()), ptrType(PointerType::getUnqual(context)),
          intType(module.getDataLayout().getIntPtrType(context)), entryType(StructType::get(context, {ptrType, ptrType, intType})),
          tableType(StructType::get(context, {ptrType, ptrType, intType}))
    {
    }

    // one of the kind for all the modules linked together, and not another library's
    void makeShared(GlobalObject *object)
    {
        object->setLinkage(GlobalValue::LinkOnceODRLinkage);
        object->setVisibility(GlobalValue::HiddenVisibility);
        if (Triple(module.getTargetTriple()).supportsCOMDAT())
        {
            object->setComdat(module.getOrInsertComdat(object->getName()));
        }
    }

    // the chain of tables: `Table *`; and what looks in the other libraries' chains, null without any
    GlobalVariable *sharedPointer(StringRef name)
    {
        if (auto *global = module.getNamedGlobal(name))
        {
            return global;
        }

        auto *global = new GlobalVariable(module, ptrType, false, GlobalValue::LinkOnceODRLinkage, ConstantPointerNull::get(ptrType), name);
        makeShared(global);
        return global;
    }

    GlobalVariable *chain()
    {
        return sharedPointer("__tslang_function_adapters");
    }

    GlobalVariable *elsewhere()
    {
        return sharedPointer("__tslang_function_adapters_elsewhere");
    }

    struct Adapter
    {
        Function *function;
        Function *callee;
        AdapterKind kind;
    };

    // the module's own table put in the chain, and the chain made known, before the program's constructors
    void addTable(ArrayRef<Adapter> adapters, bool shares)
    {
        auto *add = Function::Create(FunctionType::get(Type::getVoidTy(context), false), GlobalValue::InternalLinkage,
                                     ".function_adapters.add", module);
        add->addFnAttr(Attribute::NoUnwind);
        IRBuilder<> builder(BasicBlock::Create(context, "entry", add));
        if (!adapters.empty())
        {
            SmallVector<Constant *> entries;
            for (auto &adapter : adapters)
            {
                // (an imported function's address is not one the linker knows: the constructor puts it there)
                auto *callee = adapter.callee && !adapter.callee->hasDLLImportStorageClass()
                                   ? static_cast<Constant *>(adapter.callee)
                                   : ConstantPointerNull::get(ptrType);
                entries.push_back(ConstantStruct::get(entryType, {adapter.function, callee, ConstantInt::get(intType, adapter.kind)}));
            }

            auto *arrayType = ArrayType::get(entryType, entries.size());
            auto *list = new GlobalVariable(module, arrayType, false, GlobalValue::InternalLinkage, ConstantArray::get(arrayType, entries),
                                            ".function_adapters.list");
            auto *table = new GlobalVariable(module, tableType, false, GlobalValue::InternalLinkage,
                                             ConstantStruct::get(tableType, {ConstantPointerNull::get(ptrType), list,
                                                                             ConstantInt::get(intType, entries.size())}),
                                             ".function_adapters.table");
            for (auto [index, adapter] : enumerate(adapters))
            {
                if (adapter.callee && adapter.callee->hasDLLImportStorageClass())
                {
                    auto *entry = builder.CreateConstInBoundsGEP2_32(arrayType, list, 0, index);
                    builder.CreateStore(adapter.callee, builder.CreateStructGEP(entryType, entry, 1));
                }
            }

            builder.CreateStore(builder.CreateLoad(ptrType, chain()), table);
            builder.CreateStore(table, chain());
        }

        if (shares)
        {
            auto share = module.getOrInsertFunction("__tslang_share_function_adapters", FunctionType::get(ptrType, {ptrType}, false));
            builder.CreateStore(builder.CreateCall(share, {chain()}), elsewhere());
        }

        builder.CreateRetVoid();
        appendToGlobalCtors(module, add, FIRST_GLOBAL_CONSTRUCTOR_PRIORITY);
    }

    // `Entry *(iptr code)`: the adapter whose code it is, null for none
    Function *findFunction()
    {
        auto name = "__tslang_find_function_adapter";
        if (auto *function = module.getFunction(name))
        {
            return function;
        }

        auto *type = FunctionType::get(ptrType, {intType}, false);
        auto *function = Function::Create(type, GlobalValue::LinkOnceODRLinkage, name, module);
        makeShared(function);
        function->addFnAttr(Attribute::NoUnwind);
        auto *code = function->getArg(0);
        auto *entry = BasicBlock::Create(context, "entry", function);
        auto *tables = BasicBlock::Create(context, "tables", function);
        auto *table = BasicBlock::Create(context, "table", function);
        auto *entries = BasicBlock::Create(context, "entries", function);
        auto *look = BasicBlock::Create(context, "look", function);
        auto *next = BasicBlock::Create(context, "next", function);
        auto *found = BasicBlock::Create(context, "found", function);
        auto *others = BasicBlock::Create(context, "others", function);
        auto *ask = BasicBlock::Create(context, "ask", function);
        auto *none = BasicBlock::Create(context, "none", function);
        auto *null = ConstantPointerNull::get(ptrType);
        auto *zero = ConstantInt::get(intType, 0);

        IRBuilder<> builder(entry);
        auto *first = builder.CreateLoad(ptrType, chain());
        builder.CreateBr(tables);

        builder.SetInsertPoint(tables);
        auto *at = builder.CreatePHI(ptrType, 2);
        at->addIncoming(first, entry);
        builder.CreateCondBr(builder.CreateICmpEQ(at, null), others, table);

        builder.SetInsertPoint(table);
        auto *list = builder.CreateLoad(ptrType, builder.CreateStructGEP(tableType, at, 1));
        auto *count = builder.CreateLoad(intType, builder.CreateStructGEP(tableType, at, 2));
        builder.CreateBr(entries);

        builder.SetInsertPoint(entries);
        auto *index = builder.CreatePHI(intType, 2);
        index->addIncoming(zero, table);
        auto *more = BasicBlock::Create(context, "more", function);
        builder.CreateCondBr(builder.CreateICmpULT(index, count), look, more);

        builder.SetInsertPoint(more);
        at->addIncoming(builder.CreateLoad(ptrType, at), more);
        builder.CreateBr(tables);

        builder.SetInsertPoint(look);
        auto *each = builder.CreateInBoundsGEP(entryType, list, index);
        auto *itsCode = builder.CreatePtrToInt(builder.CreateLoad(ptrType, each), intType);
        builder.CreateCondBr(builder.CreateICmpEQ(itsCode, code), found, next);

        builder.SetInsertPoint(next);
        index->addIncoming(builder.CreateAdd(index, ConstantInt::get(intType, 1)), next);
        builder.CreateBr(entries);

        builder.SetInsertPoint(found);
        builder.CreateRet(each);

        builder.SetInsertPoint(others);
        auto *lookElsewhere = builder.CreateLoad(ptrType, elsewhere());
        builder.CreateCondBr(builder.CreateICmpEQ(lookElsewhere, null), none, ask);

        builder.SetInsertPoint(ask);
        builder.CreateRet(builder.CreateCall(type, lookElsewhere, {code}));

        builder.SetInsertPoint(none);
        builder.CreateRet(null);
        return function;
    }

    // what a function calls once its adapters are looked through, with its `this`: an adapter may call another one
    Function *originalFunction()
    {
        auto name = "__tslang_original_function";
        if (auto *function = module.getFunction(name))
        {
            return function;
        }

        auto *find = findFunction();
        auto *functionType = StructType::get(context, {intType, intType});
        auto *function = Function::Create(FunctionType::get(functionType, {intType, intType}, false), GlobalValue::LinkOnceODRLinkage,
                                          name, module);
        makeShared(function);
        function->addFnAttr(Attribute::NoUnwind);
        auto *entry = BasicBlock::Create(context, "entry", function);
        auto *look = BasicBlock::Create(context, "look", function);
        auto *through = BasicBlock::Create(context, "through", function);
        auto *calls = BasicBlock::Create(context, "calls", function);
        auto *boxed = BasicBlock::Create(context, "boxed", function);
        auto *boxedWithThis = BasicBlock::Create(context, "boxed_with_this", function);
        auto *done = BasicBlock::Create(context, "done", function);
        auto *zero = ConstantInt::get(intType, 0);
        auto *one = ConstantInt::get(intType, 1);

        IRBuilder<> builder(entry);
        builder.CreateBr(look);

        builder.SetInsertPoint(look);
        auto *code = builder.CreatePHI(intType, 4);
        auto *thisValue = builder.CreatePHI(intType, 4);
        auto *left = builder.CreatePHI(intType, 4);
        auto from = [&](Value *itsCode, Value *itsThis, Value *itsLeft, BasicBlock *block) {
            code->addIncoming(itsCode, block);
            thisValue->addIncoming(itsThis, block);
            left->addIncoming(itsLeft, block);
        };
        // (as many adapters over one another at most: a linker that folds functions of identical code into one could make
        // a circle of them)
        const auto maxAdapters = 32;
        from(function->getArg(0), function->getArg(1), ConstantInt::get(intType, maxAdapters), entry);
        auto *adapter = builder.CreateCall(find, {code});
        auto *isDone = builder.CreateOr(builder.CreateIsNull(adapter), builder.CreateICmpEQ(left, zero));
        builder.CreateCondBr(isDone, done, through);

        builder.SetInsertPoint(through);
        auto *less = builder.CreateSub(left, one);
        auto *kind = builder.CreateLoad(intType, builder.CreateStructGEP(entryType, adapter, 2));
        builder.CreateCondBr(builder.CreateICmpEQ(kind, ConstantInt::get(intType, CallsCallee)), calls, boxed);

        builder.SetInsertPoint(calls);
        auto *callee = builder.CreatePtrToInt(builder.CreateLoad(ptrType, builder.CreateStructGEP(entryType, adapter, 1)), intType);
        from(callee, thisValue, less, calls);
        builder.CreateBr(look);

        // the function value is the box's one field
        builder.SetInsertPoint(boxed);
        auto *box = builder.CreateIntToPtr(thisValue, ptrType);
        auto *heldCode = builder.CreateLoad(intType, box);
        from(heldCode, zero, less, boxed);
        builder.CreateCondBr(builder.CreateICmpEQ(kind, ConstantInt::get(intType, HoldsPlain)), look, boxedWithThis);

        builder.SetInsertPoint(boxedWithThis);
        auto *heldThis = builder.CreateLoad(intType, builder.CreateConstInBoundsGEP1_32(intType, box, THIS_VALUE_INDEX));
        from(heldCode, heldThis, less, boxedWithThis);
        builder.CreateBr(look);

        builder.SetInsertPoint(done);
        Value *result = PoisonValue::get(functionType);
        result = builder.CreateInsertValue(result, code, 0);
        result = builder.CreateInsertValue(result, thisValue, 1);
        builder.CreateRet(result);
        return function;
    }

    // `__tslang_same_function(code, this, code, this)`, which a comparison of two functions calls
    void defineSameFunction(Function *function)
    {
        auto *original = originalFunction();
        // (with --di its declaration is given one, which only a function of the source has)
        function->setSubprogram(nullptr);
        makeShared(function);
        function->addFnAttr(Attribute::NoUnwind);
        auto *entry = BasicBlock::Create(context, "entry", function);
        auto *same = BasicBlock::Create(context, "same", function);
        auto *look = BasicBlock::Create(context, "look", function);
        IRBuilder<> builder(entry);
        auto *isSame = builder.CreateAnd(builder.CreateICmpEQ(function->getArg(0), function->getArg(2)),
                                         builder.CreateICmpEQ(function->getArg(1), function->getArg(3)));
        builder.CreateCondBr(isSame, same, look);

        builder.SetInsertPoint(same);
        builder.CreateRet(builder.getTrue());

        builder.SetInsertPoint(look);
        auto *left = builder.CreateCall(original, {function->getArg(0), function->getArg(1)});
        auto *right = builder.CreateCall(original, {function->getArg(2), function->getArg(3)});
        auto isPartSame = [&](unsigned index) {
            return builder.CreateICmpEQ(builder.CreateExtractValue(left, index), builder.CreateExtractValue(right, index));
        };
        auto *isCodeSame = isPartSame(0);
        builder.CreateRet(builder.CreateAnd(isCodeSame, isPartSame(1)));
    }

  private:
    Module &module;
    LLVMContext &context;
    PointerType *ptrType;
    IntegerType *intType;
    // {code, callee, kind}
    StructType *entryType;
    // {next, entries, count}
    StructType *tableType;
};

} // namespace

PreservedAnalyses ts::FunctionAdaptersPass::run(Module &M, ModuleAnalysisManager &MAM)
{
    SmallVector<Builder::Adapter> adapters;
    StringMap<Function *> firstOf;
    for (auto &function : M)
    {
        if (!function.hasFnAttribute(ADAPTER_FUNCTION_ATTR_NAME))
        {
            continue;
        }

        auto name = function.getFnAttribute(ADAPTER_FUNCTION_ATTR_NAME).getValueAsString();
        function.removeFnAttr(ADAPTER_FUNCTION_ATTR_NAME);
        if (function.isDeclaration() || !function.hasAddressTaken())
        {
            continue;
        }

        if (name == ADAPTER_HOLDS_PLAIN || name == ADAPTER_HOLDS_WITH_THIS)
        {
            adapters.push_back({&function, nullptr, name == ADAPTER_HOLDS_PLAIN ? HoldsPlain : HoldsWithThis});
            continue;
        }

        // Inlined into its adapters and gone, or a function of this module nothing gives out: there is none to compare
        // with it, but its adapters with one another, by the first of them
        auto *callee = M.getFunction(name);
        if (!callee || (callee->hasLocalLinkage() && !callee->hasAddressTaken()))
        {
            auto [first, isFirst] = firstOf.try_emplace(name.str(), &function);
            if (isFirst)
            {
                continue;
            }

            callee = first->second;
        }

        adapters.push_back({&function, callee, CallsCallee});
    }

    auto *same = M.getFunction(SAME_FUNCTION_NAME);
    auto isCompared = same && same->isDeclaration() && !same->use_empty();
    if (adapters.empty() && !isCompared && !forOthers)
    {
        return PreservedAnalyses::all();
    }

    Builder builder(M);
    if (isCompared)
    {
        builder.defineSameFunction(same);
    }

    if (!adapters.empty() || shares)
    {
        builder.addTable(adapters, shares);
    }

    return PreservedAnalyses::none();
}
