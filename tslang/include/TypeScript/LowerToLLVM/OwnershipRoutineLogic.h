#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_OWNERSHIPROUTINELOGIC_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_OWNERSHIPROUTINELOGIC_H_

#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptOps.h"

#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "TypeScript/LowerToLLVM/TypeHelper.h"
#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/CodeLogicHelper.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelperBase.h"
#include "TypeScript/LowerToLLVM/ArrayLayout.h"
#include "TypeScript/LowerToLLVM/TypeDescriptorLogic.h"
#include "TypeScript/LowerToLLVM/DiscriminatedUnionLogic.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

// Generates, once per type, the routine that drops one reference to a value of that type:
// each heap block it owns loses a reference, and the ones that lose their last are destroyed -
// their fields released in turn, then freed. The routine's address goes in the type's
// descriptor (TYPE_DESCR_RELEASE), which is the only thing that references it -- nothing calls
// these yet. See docs/reference-counting-evaluation.md sections 9.4 and 9.6.
//
// The routines are reference-counting shaped in every memory model, because they are dead code
// in all but `-mm=rc`, and one shape is simpler than two. Only `-mm=rc` initialises the count
// they read (LLVMCodeHelperBase::_MemoryAlloc).
//
// Calling convention: the routine takes a pointer to the *storage holding* a value of the
// type, not the value. That is uniform across value categories - a class field, an "any"
// payload slot and a local variable are all addressed the same way - and it is what lets a
// field's release be a plain call with a GEP.
class OwnershipRoutineLogic
{
    Operation *op;
    PatternRewriter &rewriter;
    const TypeConverter *typeConverter;
    CompileOptions &compileOptions;
    // building the retain routines of a retain --own-fallback=count kept (emitCountedRetainValue):
    // their leaves add an extra owner (emitExtraIncRef), and they have names of their own
    bool countedRetains = false;

  public:
    OwnershipRoutineLogic(Operation *op, PatternRewriter &rewriter, const TypeConverter *typeConverter,
                        CompileOptions &compileOptions)
        : op(op), rewriter(rewriter), typeConverter(typeConverter), compileOptions(compileOptions)
    {
    }

    // === Retains kept by --own-fallback=count (`__own_counted`; own rc fallback design, section 2) ===
    //
    // Under own a retain inference kept is one more owner: what the value of `type` holds gets an
    // extra owner where an rc retain would take a reference - the block of a string, class or object
    // instance, `any` box or array; through an optional, an untagged union, an inline record and an
    // interface's `this`. A Shared<T> handle inside keeps its rc count (spec 23.2). A WeakRef copied
    // takes a weak count, as anywhere.
    //
    // What reaches its block only through a type descriptor - a tagged union's payload, a closure's
    // capture box - is not: under own a descriptor has no retain routine (TypeOfOpLowering), and one
    // skipped would free the object early. emitCountedRetain* report it instead (false).
    bool canCountRetainOf(mlir::Type typeIn)
    {
        auto type = MLIRTypeHelper::stripValueType(typeIn);
        if (!ownsHeapMemory(type) || isPlainBlockType(type) || isa<mlir_ts::WeakRefType>(type) ||
            isa<mlir_ts::ArrayType>(type) || isa<mlir_ts::InterfaceType>(type))
        {
            return true;
        }

        // a closure: an extra owner of its capture box, a block of its own whose release asks for one first
        // (retainClosureBoxExtraOwner) - not through the box's descriptor
        if (isa<mlir_ts::BoundFunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type))
        {
            return true;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
            mlir::Type baseType;
            return !mth.isUnionTypeNeedsTag(op->getLoc(), unionType, baseType) && canCountRetainOf(baseType);
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return canCountRetainOf(optionalType.getElementType());
        }

        return llvm::all_of(getFieldTypes(type), [&](mlir::Type fieldType) { return canCountRetainOf(fieldType); });
    }

    bool emitCountedRetainValue(mlir::Type type, mlir::Value value)
    {
        if (!canCountRetainOf(type))
        {
            return false;
        }

        llvm::SaveAndRestore<bool> counting(countedRetains, true);
        emitRetainValue(type, value);
        return true;
    }

    bool emitCountedRetainSlot(mlir::Type type, mlir::Value slotPtr)
    {
        if (!canCountRetainOf(type))
        {
            return false;
        }

        llvm::SaveAndRestore<bool> counting(countedRetains, true);
        retainSlot(type, slotPtr);
        return true;
    }

    // Symbol name of the routine for `type`, generating it if needed. Empty when the type
    // owns no heap memory, in which case the descriptor's release slot stays null - a null
    // slot means "nothing to release", not "unknown".
    // A generated ownership routine belongs to no user function, so it must not carry that
    // function's DISubprogram - but it must still carry a location.
    //
    // Every op in one of these routines is built with `op->getLoc()`, the location of whatever
    // op triggered the generation, because that is the only location in scope. Under `--di` that
    // is a FusedLoc carrying the *enclosing* function's DISubprogram, and the translation
    // attaches it to whatever function it lands on - so `main`'s subprogram was attached to
    // `tsrel_...`, `tsret_...`, `__tslang_inc_ref` and `__tslang_free_block` as well, and
    // "DISubprogram attached to more than one function" failed the module. No reference-counted
    // program could be built with debug info at all, in any tier.
    //
    // Dropping the location entirely does not work, and the way it fails is worth recording:
    // `DIScopeForLLVMFuncOpPass` then *gives* the routine a fresh subprogram of its own, and its
    // body ops - now at unknown locations - trip the opposite check, "inlinable function call in
    // a function with a DISubprogram location must have a debug location".
    //
    // So the subprogram is peeled off and the file/line underneath it kept. The routine reaches
    // that pass with no subprogram and a real location, gets one of its own, and every op in it
    // still has somewhere to hang. Section 9.69.
    // Reduces a location to its plain file/line, discarding every layer of debug scope wrapped
    // around it - the fused DISubprogram, a fused DILocalVariable, a call-site chain.
    //
    // Peeling only the subprogram is not enough, and how that fails is worth recording: an op
    // whose location is fused with a DILocalVariable still names a scope inside the *user*
    // function, so the routine gets "!dbg attachment points at wrong subprogram for function"
    // instead. These routines have no source variables and no call sites of their own, so
    // there is nothing here worth keeping above the file and line.
    static mlir::Location plainLocation(mlir::Location loc)
    {
        if (auto fused = mlir::dyn_cast<mlir::FusedLoc>(loc))
        {
            auto nested = fused.getLocations();
            return nested.empty() ? mlir::UnknownLoc::get(loc.getContext()) : plainLocation(nested.front());
        }

        if (auto callSite = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
        {
            return plainLocation(callSite.getCallee());
        }

        // A NameLoc wraps the location it names rather than replacing it, so a scope can hide
        // one layer further in: `loc("sAny"(fused<#di_subprogram<main>>[...]))` is what a block
        // argument of a generated routine carries, and unwrapping only the fused and call-site
        // forms walks straight past it.
        if (auto named = mlir::dyn_cast<mlir::NameLoc>(loc))
        {
            return plainLocation(named.getChildLoc());
        }

        return loc;
    }

    // The module's source file, line 1: where a routine goes when the op that made it has no location
    // of its own (a global's initializer filled at run time is built at none). Unknown, the routine is
    // the "dropping the location" case above: a subprogram from DIScopeForLLVMFuncOpPass, and its calls
    // into the other routines at no location - which the verifier rejects.
    static mlir::Location moduleFileLocation(mlir::LLVM::LLVMFuncOp funcOp)
    {
        auto module = funcOp->getParentOfType<mlir::ModuleOp>();
        if (!module)
        {
            return mlir::UnknownLoc::get(funcOp->getContext());
        }

        if (auto fileLoc = module->getLoc()->findInstanceOf<mlir::FileLineColLoc>())
        {
            return mlir::FileLineColLoc::get(fileLoc.getFilename(), 1, 1);
        }

        if (auto unit = module->getLoc()->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DICompileUnitAttr>>())
        {
            if (auto file = unit.getMetadata().getFile())
            {
                llvm::SmallString<256> path(file.getDirectory().getValue());
                llvm::sys::path::append(path, file.getName().getValue());
                return mlir::FileLineColLoc::get(funcOp->getContext(), path, 1, 1);
            }
        }

        return mlir::UnknownLoc::get(funcOp->getContext());
    }

    static void dropDebugLocations(mlir::LLVM::LLVMFuncOp funcOp)
    {
        auto fallback = moduleFileLocation(funcOp);
        auto plainOrFile = [&](mlir::Location loc) {
            auto plain = plainLocation(loc);
            return mlir::isa<mlir::UnknownLoc>(plain) ? fallback : plain;
        };

        funcOp->setLoc(plainOrFile(funcOp->getLoc()));
        funcOp->walk([&](mlir::Operation *nested) { nested->setLoc(plainOrFile(nested->getLoc())); });

        // Block arguments carry locations of their own, and walking operations does not reach
        // them. They become phis, so leaving them alone leaves the routine with
        // `%11 = phi i64 ..., !dbg !39` naming the user function's scope - the same "wrong
        // subprogram" complaint, arriving from the one place the operation walk cannot see.
        funcOp->walk([&](mlir::Block *block) {
            for (auto arg : block->getArguments())
            {
                arg.setLoc(plainOrFile(arg.getLoc()));
            }
        });
    }

    std::string getOrCreateReleaseRoutine(mlir::Type type)
    {
        if (!ownsHeapMemory(type))
        {
            return {};
        }

        auto name = getRoutineName(type);
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

        // the symbol must exist before the body is built: a recursive type (`class Node {
        // next: Node }`) reaches its own routine while generating it
        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        buildBody(type, entryBlock->getArgument(0));

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // -mm=own: the release routine of one borrowing record's box (own spec 32), an object whose
    // `borrowed` fields hold values the record does not own. Like the object's own routine, but it
    // leaves those fields to their owners. Made for the interface tag of each box marked so where it
    // is made (OWN_RECORD_BORROWED_FIELDS_ATTR_NAME), so the routine travels with the value.
    std::string getOrCreateRecordReleaseRoutine(mlir::Type type, ArrayRef<int32_t> borrowed)
    {
        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
        if (!objectType || borrowed.empty() || !ownsHeapMemory(type))
        {
            return getOrCreateReleaseRoutine(type);
        }

        std::stringstream nameStream;
        nameStream << "tsrelrec_" << MLIRHelper::hashOfType(type);
        for (auto index : borrowed)
        {
            nameStream << "_" << index;
        }

        auto name = nameStream.str();
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        auto instanceValue = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), entryBlock->getArgument(0));
        emitIfLastReference(instanceValue, [&]() {
            releaseFields(objectType.getStorageType(), instanceValue, /*nullReleased=*/false, borrowed, {}, /*ofObject=*/true);
            emitRestOfObject(objectType.getStorageType(), instanceValue, REST_RELEASE);
            emitFreeBlock(instanceValue);
        });

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // === The rest of an object (#2764) ===
    //
    // An object given as a type of fewer fields (`return { f() { return k; } }` as `{ f(): number }`) is the same
    // block, released and shared by the routines of the type it is seen as, which know nothing of its other fields:
    // what those held leaked. So a block of an object that owns something ends with the address of a routine of the type
    // it was made as, and the first half of its header (a string's length, 0 in other blocks) says where that address
    // is. A release that sees fewer fields than that calls the routine for the fields past its own.
    //
    // `void tsrest_<type>(ptr object, i32 from, i32 what)`: releases (REST_RELEASE) or shares (REST_SHARE) each
    // field at or past the offset `from`.
    static constexpr int32_t REST_RELEASE = 0;
    static constexpr int32_t REST_SHARE = 1;

    // The record with one more pointer after its fields: that pointer's offset is where the fields end. Null when the
    // record is of another shape.
    LLVM::LLVMStructType getRecordWithRest(mlir::Type recordType)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto structType = dyn_cast<LLVM::LLVMStructType>(tch.convertType(recordType));
        if (!structType || structType.isOpaque() || structType.getBody().size() != getFieldTypes(recordType).size())
        {
            return {};
        }

        llvm::SmallVector<mlir::Type> fields(structType.getBody().begin(), structType.getBody().end());
        fields.push_back(th.getPtrType());
        return LLVM::LLVMStructType::getLiteral(rewriter.getContext(), fields, structType.isPacked());
    }

    // The block of an object made as this record: the record, then the address of its rest routine - past the record's tail
    // padding, which a copy of the whole record writes too (wasm32's `{ id: number, name: string }`: 8, 4 and 4 bytes)
    LLVM::LLVMStructType getBlockWithRest(mlir::Type recordType)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        return LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {tch.convertType(recordType), th.getPtrType()});
    }

    // the offset of a field, or for one index 1 past a record the record's size, as `intType`
    mlir::Value emitOffsetOf(mlir::Location loc, mlir::Type intType, LLVM::LLVMStructType recordType, ArrayRef<LLVM::GEPArg> indices)
    {
        TypeHelper th(rewriter);
        auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto field = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), recordType, null, indices);
        return rewriter.create<LLVM::PtrToIntOp>(loc, intType, field);
    }

    // whether an object made as this record needs a rest routine: some field of it owns something
    bool hasRest(mlir::Type recordType)
    {
        return compileOptions.tracksOwnership() && getRecordWithRest(recordType) &&
               llvm::any_of(getFieldTypes(recordType), [&](mlir::Type fieldType) {
                   auto refType = dyn_cast<mlir_ts::RefType>(fieldType);
                   return refType ? isa<mlir_ts::TupleType>(refType.getElementType()) : ownsHeapMemory(fieldType);
               });
    }

    std::string getOrCreateRestRoutine(mlir::Type recordType, ArrayRef<int32_t> borrowed)
    {
        std::stringstream nameStream;
        nameStream << "tsrest_" << MLIRHelper::hashOfType(recordType);
        for (auto index : borrowed)
        {
            nameStream << "_" << index;
        }

        auto name = nameStream.str();
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto i32Type = th.getI32Type();
        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
            compileOptions, rewriter, loc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType(), i32Type, i32Type}),
            LLVM::Linkage::Internal);

        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        auto object = entryBlock->getArgument(0);
        auto from = entryBlock->getArgument(1);
        auto isWhat = [&](int32_t what) {
            return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, entryBlock->getArgument(2),
                                                 rewriter.create<LLVM::ConstantOp>(loc, i32Type, rewriter.getI32IntegerAttr(what)));
        };

        emitIfTrueBlock(isWhat(REST_RELEASE), [&]() { releaseFields(recordType, object, /*nullReleased=*/false, borrowed, from,
                                                                       /*ofObject=*/true); });
        if (sharesBlocks())
        {
            emitIfTrueBlock(isWhat(REST_SHARE), [&]() { shareFields(recordType, object, from); });
        }

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // `then` for the field `index` when it is at or past `from`, or always when there is no `from`
    void emitIfFieldFrom(mlir::Type recordType, int32_t index, mlir::Value from, llvm::function_ref<void()> then)
    {
        if (!from)
        {
            then();
            return;
        }

        auto loc = op->getLoc();
        auto offset = emitOffsetOf(loc, from.getType(), getRecordWithRest(recordType), {0, index});
        emitIfTrueBlock(rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::uge, offset, from), then);
    }

    // the size of the block of an object made as `recordType`, with its rest routine's address
    mlir::Value emitSizeWithRest(mlir::Type recordType, mlir::Type llvmIndexType)
    {
        return emitOffsetOf(op->getLoc(), llvmIndexType, getBlockWithRest(recordType), {1});
    }

    // puts the rest routine into a new block of emitSizeWithRest bytes
    void emitStoreRest(mlir::Type recordType, mlir::Value object, ArrayRef<int32_t> borrowed)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto routineName = getOrCreateRestRoutine(recordType, borrowed);
        auto blockType = getBlockWithRest(recordType);

        auto restPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), blockType, object, ArrayRef<LLVM::GEPArg>{0, 1});
        rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), routineName), restPtr);

        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        rewriter.create<LLVM::StoreOp>(loc, emitOffsetOf(loc, th.getI32Type(), blockType, {0, 1}),
                                       ch.getStringLengthPtr(loc, object));
    }

    // releases or shares the fields `object` has past those of `seenType`, the record it is seen as. One held as `object`
    // is seen as no record at all: every field is past it (#3094)
    void emitRestOfObject(mlir::Type seenType, mlir::Value object, int32_t what)
    {
        auto withRest = isa<mlir_ts::AnyType, mlir_ts::OpaqueType>(seenType)
                            ? LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {TypeHelper(rewriter).getPtrType()})
                            : getRecordWithRest(seenType);
        if (!withRest)
        {
            return;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto i32Type = th.getI32Type();

        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto restAt = rewriter.create<LLVM::LoadOp>(loc, i32Type, ch.getStringLengthPtr(loc, object));
        auto seenEnd = emitOffsetOf(loc, i32Type, withRest, {0, static_cast<int32_t>(withRest.getBody().size() - 1)});
        emitIfTrueBlock(rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, restAt, seenEnd), [&]() {
            rewriter.create<LLVM::CallOp>(
                loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), getOrCreateCallRestHelper()),
                ValueRange{object, restAt, seenEnd,
                           rewriter.create<LLVM::ConstantOp>(loc, i32Type, rewriter.getI32IntegerAttr(what))});
        });
    }

    // `void __tslang_call_rest(ptr object, i32 restAt, i32 from, i32 what)`: calls the rest routine the block has at
    // `restAt`. Never inlined: LLVM guessed the routine called, and put a comparison and a body for each into every
    // object's release - 9% of a loop that releases objects with no rest at all
    std::string getOrCreateCallRestHelper()
    {
        const char *helperName = "__tslang_call_rest";
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            return helperName;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto i32Type = th.getI32Type();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());
        auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
            compileOptions, rewriter, loc, helperName,
            th.getFunctionType(th.getVoidType(), {th.getPtrType(), i32Type, i32Type, i32Type}), LLVM::Linkage::Internal);
        helper.setPassthroughAttr(rewriter.getStrArrayAttr({"noinline", "cold"}));

        auto *entryBlock = helper.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);
        auto object = entryBlock->getArgument(0);
        auto restPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), object, ValueRange{entryBlock->getArgument(1)});
        auto routine = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), restPtr);
        rewriter.create<LLVM::CallOp>(loc, th.getFunctionType(th.getVoidType(), {th.getPtrType(), i32Type, i32Type}),
                                      ValueRange{routine, object, entryBlock->getArgument(2), entryBlock->getArgument(3)});
        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(helper);
        return helperName;
    }

    // Symbol name of the retain routine for `type`, generating it if needed. Empty when the
    // type owns no heap memory, in which case the descriptor's retain slot stays null.
    //
    // Like release, the routine addresses the storage holding a value rather than the value.
    std::string getOrCreateRetainRoutine(mlir::Type type)
    {
        if (!ownsHeapMemory(type))
        {
            return {};
        }

        auto name = getRetainRoutineName(type);
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

        // as with release, the symbol must exist before the body is built, so that a
        // recursive type reaches its own routine while generating it
        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        buildRetainBody(type, entryBlock->getArgument(0));

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // Takes one reference to `value`, whose TypeScript type is `type`. Emits nothing when the
    // type owns no heap memory. Wrapped for the same reason as emitReleaseValue.
    void emitRetainValue(mlir::Type type, mlir::Value value)
    {
        auto wrapperName = getOrCreateRetainValueRoutine(type);
        if (wrapperName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{},
                                      FlatSymbolRefAttr::get(rewriter.getContext(), wrapperName), ValueRange{value});
    }

    // Drops one reference held by `value`, whose TypeScript type is `type`. Emits nothing
    // when the type owns no heap memory.
    //
    // The per-type routines address storage rather than values, so this goes through a small
    // value-taking wrapper. Its alloca sits in the wrapper's own entry block, which keeps
    // every caller from having to find a safe place for one - a release inside a loop must not
    // grow the frame - and LLVM inlines and promotes the whole thing away.
    // -mm=own: the release of a borrowing record's box seen as its object type (own spec 32, object-literal
    // references): the record's routine, which leaves the `borrowed` fields to their owners
    void emitReleaseRecordValue(mlir::Type type, mlir::Value value, ArrayRef<int32_t> borrowed)
    {
        std::string prefix = "tsrelvr_";
        for (auto index : borrowed)
        {
            prefix += std::to_string(index) + "_";
        }

        auto wrapperName = getOrCreateValueWrapper(type, getOrCreateRecordReleaseRoutine(type, borrowed), prefix);
        if (wrapperName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), wrapperName),
                                      ValueRange{value});
    }

    void emitReleaseValue(mlir::Type type, mlir::Value value)
    {
        auto wrapperName = getOrCreateReleaseValueRoutine(type);
        if (wrapperName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{},
                                      FlatSymbolRefAttr::get(rewriter.getContext(), wrapperName), ValueRange{value});
    }

    // An array given back without what it holds (-mm=own, OWN_SHALLOW_RELEASE_ATTR_NAME): its data
    // block and its header are freed, its elements are not, since it only borrowed them - the array a
    // rest parameter is given. A null or static header is skipped as for any release.
    void emitReleaseArrayShallow(mlir_ts::ArrayType arrayType, mlir::Value header)
    {
        TypeHelper th(rewriter);
        ArrayLayout layout(op, rewriter, typeConverter, compileOptions);
        emitIfLastReference(header, [&]() {
            auto dataSlot = layout.dataAddress(arrayType, header);
            auto dataValue = rewriter.create<LLVM::LoadOp>(op->getLoc(), th.getPtrType(), dataSlot);
            emitFreeBlock(dataValue);
            emitFreeBlock(header);
        });
    }

    // An `any` box given back without what it holds (-mm=own, OWN_SHALLOW_RELEASE_ATTR_NAME): a box made
    // of a value it only borrows, to be cast back and read (classifyBorrowingBoxes). The box's block
    // goes; the payload stays its owner's.
    void emitReleaseAnyShallow(mlir::Value boxValue)
    {
        emitIfLastReference(boxValue, [&]() { emitFreeBlock(boxValue); });
    }

    // `delete` of a box `new` made of a value type (`new (TypeOf<1>)()`, a value_ref<T>): a block with a header
    // but no release routine of its own, so a release of it did nothing and the block leaked. Nothing counts
    // references to it (its count stays 0, as made), so `delete` frees it outright, as without counting:
    // what it holds is released and the block freed. A null box is skipped.
    void emitReleaseValueRef(mlir_ts::ValueRefType valueRefType, mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *freeBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto notNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, payloadPtr, null);
        rewriter.create<LLVM::CondBrOp>(loc, notNull, freeBlock, continuationBlock);

        rewriter.setInsertionPointToEnd(freeBlock);
        releaseSlot(valueRefType.getElementType(), payloadPtr);
        emitFreeBlock(payloadPtr);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // What destroying a block of `storageType` at `payloadPtr` releases, without freeing the block:
    // a promoted object's fields when its frame is done with it (ts.ReleaseContents). Each field
    // given back is nulled, so that the block never holds a reference it no longer owns: a second
    // ts.ReleaseContents, or a release of a field, finds nothing to give back. At a return the
    // stores are dead, and LLVM drops them.
    void emitReleaseContents(mlir::Type storageType, mlir::Value payloadPtr)
    {
        releaseFields(storageType, payloadPtr, /*nullReleased=*/true);
    }

    // a function value in a field of the object it is bound to, a method of a literal made for a type with a function field
    // (MLIRGenImpl::setHeldMethods): the object does not count itself, so there is nothing to give back. `then` for any other
    void emitIfNotBoundTo(mlir::Value object, mlir::Type fieldType, mlir::Value fieldPtr, llvm::function_ref<void()> then)
    {
        auto optionalType = dyn_cast<mlir_ts::OptionalType>(fieldType);
        auto funcType = optionalType ? optionalType.getElementType() : fieldType;
        if (!object || !isa<mlir_ts::HybridFunctionType>(funcType) || compileOptions.memoryModel == MemoryModelOwn)
        {
            then();
            return;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto loc = op->getLoc();
        auto valuePtr = fieldPtr;
        if (optionalType)
        {
            valuePtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), tch.convertType(optionalType), fieldPtr,
                                                    ArrayRef<LLVM::GEPArg>{0, OPTIONAL_VALUE_INDEX});
        }

        auto thisPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), tch.convertType(funcType), valuePtr,
                                                    ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});
        auto boundTo = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), thisPtr);
        emitIfTrue(rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, boundTo, object), then);
    }

    // Drops one reference held by the value in `slotPtr`, whose TypeScript type is `type`.
    // Emits nothing when the type owns no heap memory.
    //
    // The slot-taking form is what `ts.ReleaseSlot` lowers to: MLIRGen already has the
    // variable's storage in hand, so going through emitReleaseValue's alloca wrapper would
    // only spill a value that was already in memory.
    void emitReleaseSlot(mlir::Type type, mlir::Value slotPtr)
    {
        releaseSlot(type, slotPtr);
    }

    // Takes one reference on the value in `slotPtr`. The mirror of emitReleaseSlot.
    void emitRetainSlot(mlir::Type type, mlir::Value slotPtr)
    {
        retainSlot(type, slotPtr);
    }

    // === Capture cells ===
    //
    // A variable captured by reference does not live in its frame: its storage is a heap block
    // of its own, so that the frame and every closure over it read and write the same value.
    // `cellPtr` addresses that block, and these two count owners *of the block* - which is a
    // different question from emitRetainSlot/emitReleaseSlot, who count owners of the value in
    // it. See docs/reference-counting-evaluation.md section 9.34.

    void emitRetainCell(mlir::Value cellPtr)
    {
        emitIncRef(cellPtr);
    }

    // The value goes back before the block does, and in that order: releasing it reads the
    // cell. A cell that borrows its value (-mm=own, OWN_CELL_BORROWS_ATTR_NAME) frees itself only.
    void emitReleaseCell(mlir::Type contentsType, mlir::Value cellPtr, bool borrowsContents = false)
    {
        emitIfLastReference(cellPtr, [&]() {
            if (!borrowsContents)
            {
                releaseSlot(contentsType, cellPtr);
            }

            emitFreeBlock(cellPtr);
        });
    }

    // === Capture boxes ===
    //
    // A closure's `this` is a heap block with one field per captured variable, and it owns two
    // different things at once: the cell of each variable captured by reference, and whatever
    // the inline copy of each variable captured by value owns. The generic record routines
    // handle only the second - a RefType field is storage a value does not own, everywhere
    // else in the compiler - so a capture box gets routines of its own.
    //
    // They are keyed by the capture's own `ref<tuple<..>>` type rather than by the box's
    // `object<tuple<..>>`, so that the descriptor and the routines cannot collide with the
    // generic ones for an object of the same shape.
    std::string getOrCreateCaptureBoxReleaseRoutine(mlir_ts::RefType captureRefType)
    {
        return buildCaptureBoxRoutine(captureRefType, "tsrelcb_", /*retaining=*/false);
    }

    // -mm=own's box of a closure that does not escape (OWN_BORROWS_CAPTURES_ATTR_NAME): it borrows
    // every cell and every value it holds from the frame that built it, so it frees itself only.
    std::string getOrCreateCaptureBoxFreeRoutine(mlir_ts::RefType captureRefType)
    {
        return buildCaptureBoxRoutine(captureRefType, "tsfrecb_", /*retaining=*/false, /*holdsNothing=*/true);
    }

    // Copying a closure duplicates its one reference to the box and nothing else - what the
    // box holds is not duplicated - so this stops at the block, as an object's retain does.
    // -mm=own: the box of a generator whose state object borrows from its arguments
    // (OWN_BORROWING_FIELDS_ATTR_NAME): it frees each cell, but what the cells hold is the caller's.
    std::string getOrCreateCaptureBoxCellsRoutine(mlir_ts::RefType captureRefType)
    {
        return buildCaptureBoxRoutine(captureRefType, "tsrelcbc_", /*retaining=*/false, /*holdsNothing=*/false,
                                      /*borrowsContents=*/true);
    }

    std::string getOrCreateCaptureBoxRetainRoutine(mlir_ts::RefType captureRefType)
    {
        return buildCaptureBoxRoutine(captureRefType, "tsretcb_", /*retaining=*/true);
    }

    // Does a value of this type own heap memory, directly or through its fields? The same
    // question decides both directions: a type with nothing to release has nothing to retain.
    //
    // The answer lives in MLIRTypeHelper because MLIRGen has to ask it too - it is what
    // decides whether a local is an owner - and the two sides disagreeing would place retains
    // that never pair with a release.
    bool ownsHeapMemory(mlir::Type type)
    {
        MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
        return mth.ownsHeapMemory(op->getLoc(), type);
    }

    // Gives back the references held by `count` elements starting at `startIndex`, in an array
    // whose data begins at `dataPtr`.
    //
    // `splice` is what needs this: the elements it removes are memmoved over, so the references
    // in those slots are dropped on the floor rather than released. Every other insertion point
    // in this arc sits in MLIRGen, where the number of elements involved is a compile-time
    // matter; here it is a runtime value known only at this level, which is why this one release
    // is emitted from the lowering. See §9.74.
    //
    // Emitted **only under `-mm=rc`**, and that check cannot be skipped. The release routines are
    // reference-counting shaped in every memory model and are dead weight under `gc` (§9.4); what
    // keeps them dead there is that `ts.Release` erases on the way to LLVM (§9.10). A direct call
    // planted by a lowering has no such eraser in front of it, so without this guard `gc` would
    // start freeing objects it is still tracing.
    void emitReleaseArrayElements(mlir::Type elementType, mlir::Value dataPtr, mlir::Value startIndex,
                                  mlir::Value count)
    {
        if (!compileOptions.tracksOwnership())
        {
            return;
        }

        auto routineName = getOrCreateReleaseRoutine(elementType);
        if (routineName.empty())
        {
            return;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmElementType = tch.convertType(elementType);

        emitCountedLoop(count, [&](mlir::Value index) {
            auto offset = rewriter.create<LLVM::AddOp>(loc, index.getType(), index, startIndex);
            auto elementPtr =
                rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmElementType, dataPtr, ValueRange{offset});
            rewriter.create<LLVM::CallOp>(loc, TypeRange{},
                                          FlatSymbolRefAttr::get(rewriter.getContext(), routineName),
                                          ValueRange{elementPtr});
        });
    }

    // Takes one more reference for each of the `count` elements at `dataPtr`: a copy of them
    // into a new array's block (`.view()`), whose release will release them again. Only under
    // rc - own rejects a second reference to an element at compile time.
    void emitRetainArrayElements(mlir::Type elementType, mlir::Value dataPtr, mlir::Value count)
    {
        if (!compileOptions.isRefCounted())
        {
            return;
        }

        auto routineName = getOrCreateRetainRoutine(elementType);
        if (routineName.empty())
        {
            return;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmElementType = tch.convertType(elementType);

        emitCountedLoop(count, [&](mlir::Value index) {
            auto elementPtr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmElementType, dataPtr, ValueRange{index});
            rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), routineName),
                                          ValueRange{elementPtr});
        });
    }

    // Marks the block `payloadPtr` addresses HEAP_BLOCK_IMMORTAL, when there is one: what an
    // immortal global is given (own spec 25). Every release then skips it, as it skips a string
    // literal's.
    void emitMarkImmortal(mlir::Value payloadPtr)
    {
        emitIfNonNull(payloadPtr, [&]() {
            TypeHelper th(rewriter);
            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
            auto loc = op->getLoc();

            auto wordType = th.getI32Type();
            auto blockPtr = ch.getCountPtr(loc, payloadPtr);
            rewriter.create<LLVM::StoreOp>(
                loc, rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, HEAP_BLOCK_IMMORTAL)),
                blockPtr);
        });
    }

    // The same for a block that may be immortal already (ts.MakeImmortal, own's keepers): a stack
    // object's header is, and a literal's, which may be read-only, so the header is written only
    // when it is mortal.
    void emitMarkImmortalIfMortal(mlir::Value payloadPtr)
    {
        emitIfNonNull(payloadPtr, [&]() {
            TypeConverterHelper tch(typeConverter);
            TypeHelper th(rewriter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
            auto loc = op->getLoc();

            auto isMortal = emitIsMortal(payloadPtr);
            auto *currentBlock = rewriter.getInsertionBlock();
            auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
            auto *markBlock = rewriter.createBlock(continuationBlock);

            rewriter.setInsertionPointToEnd(markBlock);
            auto wordType = th.getI32Type();
            auto blockPtr = ch.getCountPtr(loc, payloadPtr);
            rewriter.create<LLVM::StoreOp>(
                loc, rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, HEAP_BLOCK_IMMORTAL)),
                blockPtr);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

            rewriter.setInsertionPointToEnd(currentBlock);
            rewriter.create<LLVM::CondBrOp>(loc, isMortal, markBlock, continuationBlock);
            rewriter.setInsertionPointToStart(continuationBlock);
        });
    }

    // ts.TakeOutOfField: what the field at `fieldPtr` (of `fieldType`) holds goes to another owner right
    // before the object at `objectPtr` (never null: the field was read through it) is released. What
    // that release does decides it, from the object's header word:
    // - immortal: it is not freed. It keeps the field, and what the field holds, which two places
    //   hold from then on, is made immortal (one pointer to a block, as before), or gains an owner
    //   the field never gives back (any other value, a handle, a WeakRef);
    // - extra owners (--own-fallback=count, in this module or another): the release takes one of them
    //   and the object stays, with its field, for the owners left. What the field holds is held by
    //   the field and by the place it is handed to: it gains an owner (a counted retain);
    // - no extra owner (0, or WeakRefs only): the release destroys the object - and a tombstone's
    //   fields are released too - so its field is emptied and the release frees nothing of the value.
    // A shared object's word is read plainly, as emitCountLoad's are: an owner, this one, holds it,
    // so other threads can only take extra owners away, and a release that turns out to be the last
    // gives the kept field's value back, which its extra owner pays for.
    // A value whose blocks are reached only through a type descriptor (a tagged union's payload, a
    // closure: canCountRetainOf) cannot be given an owner under own: its field is emptied, as before.
    // With --own-fallback=count OwnershipInferencePass never counts an object that may have such a
    // field (mayHoldDescriptorField), so no take is refused for it. That test sees this module's
    // classes only: an object of another module's class reached here through an interface, `any`,
    // `unknown` or a base class can be counted, and its field is then emptied under its other owners
    // (a null read later, never a use after free). Without the flag the object is counted only by
    // another module's result.
    void emitTakeOutOfField(mlir::Value objectPtr, mlir::Value fieldPtr, mlir::Type fieldType)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto llvmFieldType = tch.convertType(fieldType);
        auto onePointer = isa<LLVM::LLVMPointerType>(llvmFieldType);
        auto emptyField = [&]() { rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, llvmFieldType), fieldPtr); };
        if (!canCountRetainOf(fieldType))
        {
            emptyField();
            return;
        }

        auto wordType = th.getI32Type();
        auto blockPtr = ch.getCountPtr(loc, objectPtr);
        auto word = emitCountLoad(loc, wordType, blockPtr);
        auto isImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word,
                                                        emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL));
        auto extra = rewriter.create<LLVM::AndOp>(loc, wordType, word, emitConstantIndex(loc, wordType, extraOwnersMask()));
        auto hasExtra = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, extra, emitConstantIndex(loc, wordType, 0));

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *mortalBlock = rewriter.createBlock(continuationBlock);
        auto *countedBlock = rewriter.createBlock(continuationBlock);
        auto *immortalBlock = rewriter.createBlock(continuationBlock);
        auto *notImmortalBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(mortalBlock);
        emptyField();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        // (a counted retain of the field's type: an extra owner of a block, a handle's rc count, a
        // WeakRef's weak count, each of the blocks an optional, an untagged union or a record holds)
        rewriter.setInsertionPointToEnd(countedBlock);
        emitCountedRetainSlot(fieldType, fieldPtr);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(immortalBlock);
        if (onePointer && !MLIRTypeHelper::isSharedHandleType(fieldType) && !MLIRTypeHelper::isWeakRefType(fieldType))
        {
            emitMarkImmortalIfMortal(rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), fieldPtr));
        }
        else
        {
            emitCountedRetainSlot(fieldType, fieldPtr);
        }

        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        // (immortal is all ones: its extra-owner bits are set too, so it is told apart first)
        rewriter.setInsertionPointToEnd(notImmortalBlock);
        rewriter.create<LLVM::CondBrOp>(loc, hasExtra, countedBlock, mortalBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, isImmortal, immortalBlock, notImmortalBlock);
        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // === Sharing between threads ===
    //
    // `Shared.share(v)` (ts.MarkShared) sets the shared bit (Defines.h, beside HEAP_BLOCK_IMMORTAL)
    // in the header of every counted block `v` reaches, after which emitIncRef and emitDecRef
    // change those counts atomically. "Reaches" is what the release routine of the same type would
    // give back - fields, elements, an array's data block, a closure's capture box and its cells,
    // and through a descriptor (TYPE_DESCR_SHARE) whatever an `any`, an interface or a union holds -
    // so that no block another thread can reach through `v` is counted plainly. A block that is
    // already shared stops the walk below it: what it holds was marked when it was, and that is
    // also what ends the walk on a cycle. An immortal block is left alone, and has to be: a
    // literal's header may be in read-only memory.
    //
    // `rc` keeps counts on every block. Under `own` a block holds a count only of the extra owners
    // --own-fallback=count kept (own rc fallback design, section 6), in this module or in another, so
    // whether a block is counted is not known here: every mortal block reached is marked, a one-owner
    // child of a counted block too, since either thread can take a count on it. A shared block with no
    // extra owner is still destroyed by its one owner's release (emitOwnReleaseSlowPath). An array's
    // data block is not marked under own: its header is its only owner, and frees it without reading
    // its word (buildArrayBody).
    // Under gc and none the op is erased.
    bool sharesBlocks()
    {
        return compileOptions.isRefCounted() || compileOptions.memoryModel == MemoryModelOwn;
    }

    // Symbol name of the share routine for `type`, generating it if needed; empty when the type
    // owns no heap memory. Like release, it takes the storage holding a value.
    std::string getOrCreateShareRoutine(mlir::Type type)
    {
        if (!sharesBlocks() || !ownsHeapMemory(type))
        {
            return {};
        }

        std::stringstream nameStream;
        nameStream << "tsshr_" << MLIRHelper::hashOfType(type);
        auto name = nameStream.str();

        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

        // the symbol exists before the body, for a recursive type, as the release routine's does
        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        buildShareBody(type, entryBlock->getArgument(0));

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // The share routine of a closure's capture box: the box, each captured variable's cell and what
    // the cell holds, and what each field captured by value holds. Keyed by the capture's
    // `ref<tuple<..>>`, as the box's release routine is.
    std::string getOrCreateCaptureBoxShareRoutine(mlir_ts::RefType captureRefType)
    {
        if (!sharesBlocks())
        {
            return {};
        }

        std::stringstream nameStream;
        nameStream << "tsshrbox_" << MLIRHelper::hashOfType(captureRefType);
        auto name = nameStream.str();

        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, loc, name, th.getFunctionType(th.getVoidType(), {ptrTy}),
                                                        LLVM::Linkage::Internal);

        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        auto tupleType = captureRefType.getElementType();
        auto captureTupleType = dyn_cast<mlir_ts::TupleType>(tupleType);
        auto boxValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, entryBlock->getArgument(0));
        emitMarkBlockShared(boxValue, [&]() {
            auto llvmTupleType = tch.convertType(tupleType);
            for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(tupleType)))
            {
                // a @value constructor's `this` is the caller's slot, not a cell (releaseCapturedFields)
                if (captureTupleType &&
                    MLIRTypeHelper::isValueConstructorThisCapture(captureTupleType.getFields()[index].id, fieldType))
                {
                    continue;
                }

                // nor is a generator's variable: a field of the generator object, which the box borrows
                if (captureTupleType &&
                    MLIRTypeHelper::isGeneratorFieldCapture(captureTupleType.getFields()[index].id, fieldType))
                {
                    continue;
                }

                auto refFieldType = dyn_cast<mlir_ts::RefType>(fieldType);
                if (!refFieldType && !ownsHeapMemory(fieldType))
                {
                    continue;
                }

                auto fieldPtr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmTupleType, boxValue,
                                                             ArrayRef<LLVM::GEPArg>{0, (int32_t)index});
                if (refFieldType)
                {
                    // the field holds the cell's address: the cell is a counted block of its own
                    auto cellValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, fieldPtr);
                    emitMarkBlockShared(cellValue, [&]() { shareSlot(refFieldType.getElementType(), cellValue); });
                }
                else
                {
                    shareSlot(fieldType, fieldPtr);
                }
            }
        });

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // ts.MarkShared: the share routine of `type` on `value`.
    void emitShareValue(mlir::Type type, mlir::Value value)
    {
        auto wrapperName = getOrCreateValueWrapper(type, getOrCreateShareRoutine(type), "tsshrv_");
        if (wrapperName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), wrapperName),
                                      ValueRange{value});
    }

  private:
    // Field types of a record-shaped type, empty for anything else.
    llvm::SmallVector<mlir::Type> getFieldTypes(mlir::Type type)
    {
        MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
        return mth.getOwnershipFieldTypes(type);
    }

    std::string getOrCreateReleaseValueRoutine(mlir::Type type)
    {
        return getOrCreateValueWrapper(type, getOrCreateReleaseRoutine(type), "tsrelv_");
    }


    std::string getRoutineName(mlir::Type type)
    {
        std::stringstream ss;
        ss << "tsrel_" << MLIRHelper::hashOfType(type);
        return ss.str();
    }

    // The one retain routine of every type whose value is a reference to a counted block of its own -
    // string, class and object instances, a Shared<T> handle, an "any" box: buildRetainBody takes one
    // more reference to the block and nothing else for each of them, so they share it. Sharing it is
    // what lets a retain or release through an interface's tag see, by comparing the descriptor's
    // retain slot with this routine, that `this` is such a block (interfaceThisIsPlainBlock).
    static constexpr const char *PLAIN_BLOCK_RETAIN_ROUTINE = "__tslang_retain_block_slot";

    // under -mm=rc an `object` is an `any` box (MLIRGenImpl::cast boxes into it): released and shared as one
    bool isBoxedObject(mlir::Type type)
    {
        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
        return compileOptions.isRefCounted() && objectType && isa<mlir_ts::AnyType>(objectType.getStorageType());
    }

    static bool isPlainBlockType(mlir::Type type)
    {
        return isa<mlir_ts::StringType>(type) || isa<mlir_ts::ClassType>(type) || isa<mlir_ts::SharedType>(type) ||
               isa<mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type) ||
               isa<mlir_ts::ObjectType>(type) || isa<mlir_ts::AnyType>(type) || isa<mlir_ts::UnknownType>(type);
    }

    // ...and its counterpart for a retain --own-fallback=count kept: one extra owner of the block
    static constexpr const char *PLAIN_BLOCK_EXTRA_OWNER_ROUTINE = "__tslang_own_retain_block_slot";

    std::string getRetainRoutineName(mlir::Type type)
    {
        // a handle is counted the rc way in a counted retain too
        if (isPlainBlockType(type))
        {
            return countedRetains && !isa<mlir_ts::SharedType>(type) ? PLAIN_BLOCK_EXTRA_OWNER_ROUTINE
                                                                     : PLAIN_BLOCK_RETAIN_ROUTINE;
        }

        std::stringstream ss;
        ss << (countedRetains ? "tsoret_" : "tsret_") << MLIRHelper::hashOfType(type);
        return ss.str();
    }

    std::string getOrCreateRetainValueRoutine(mlir::Type type)
    {
        return getOrCreateValueWrapper(type, getOrCreateRetainRoutine(type), countedRetains ? "tsoretv_" : "tsretv_");
    }

    // A value-taking wrapper around a storage-taking routine: stores the value into an alloca
    // in the wrapper's own entry block and calls through. Keeping the alloca here rather than
    // at each call site means a retain or release inside a loop never grows the caller's
    // frame, and LLVM inlines and promotes the whole thing away.
    std::string getOrCreateValueWrapper(mlir::Type type, std::string slotRoutine, StringRef prefix)
    {
        if (slotRoutine.empty())
        {
            return {};
        }

        std::stringstream nameStream;
        nameStream << prefix.str() << MLIRHelper::hashOfType(type);
        auto name = nameStream.str();

        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        CodeLogicHelper clh(op, rewriter);

        auto loc = op->getLoc();
        auto llvmType = tch.convertType(type);

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, loc, name, th.getFunctionType(th.getVoidType(), {llvmType}),
                                                        LLVM::Linkage::Internal);

        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        auto slot = rewriter.create<LLVM::AllocaOp>(loc, th.getPtrType(), llvmType, clh.createI32ConstantOf(1));
        rewriter.create<LLVM::StoreOp>(loc, entryBlock->getArgument(0), slot);
        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), slotRoutine),
                                      ValueRange{slot});
        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // free(payload - headerSize). One generated helper rather than an inline free at every
    // site, so there is a single place for the allocator to change under `-mm=rc`.
    //
    // Only ever reached from inside emitIfLastReference, so the block is known to be mortal
    // and to have just lost its last reference.
    // === WeakRef<T> under own (spec 84; Defines.h, beside HEAP_BLOCK_IMMORTAL) ===

    mlir::Value emitConstantIndex(mlir::Location loc, mlir::Type llvmIndexType, const llvm::APInt &value)
    {
        return rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, value));
    }

    mlir::Value emitConstantIndex(mlir::Location loc, mlir::Type llvmIndexType, int64_t value)
    {
        return rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, value));
    }

    llvm::APInt deadBit()
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        return llvm::APInt::getOneBitSet(bits, bits - 2);
    }

    // the weak count: the bits below the extra owners (Defines.h, OWN_EXTRA_OWNERS_SHIFT)
    llvm::APInt weakCountMask()
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        return llvm::APInt::getLowBitsSet(bits, OWN_EXTRA_OWNERS_SHIFT(bits));
    }

  public:
    // the extra owners a block has under own beyond its first (--own-fallback=count): the bits
    // between the weak count and the dead bit, 15-29
    llvm::APInt extraOwnersMask()
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        return llvm::APInt::getBitsSet(bits, OWN_EXTRA_OWNERS_SHIFT(bits), bits - 2);
    }

    // one extra owner
    llvm::APInt extraOwnerOne()
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        return llvm::APInt::getOneBitSet(bits, OWN_EXTRA_OWNERS_SHIFT(bits));
    }

  private:

    // `then` with the target's header word and its address, when the target is mortal
    void emitIfMortalWord(mlir::Value target, llvm::function_ref<void(mlir::Value word, mlir::Value blockPtr)> then)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto wordType = th.getI32Type();
        auto blockPtr = ch.getCountPtr(loc, target);
        mlir::Value word = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
        auto mortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, word,
                                                    emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL));

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);
        rewriter.setInsertionPointToEnd(thenBlock);
        then(word, blockPtr);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, mortal, thenBlock, continuationBlock);
        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // a WeakRef made or copied: one more weak count, unless the target is immortal. A count that
    // would overflow into the extra owners makes a live target immortal instead (Defines.h). A
    // tombstone (the dead bit) must not be: immortal reads as alive (emitWeakTargetAlive), and its
    // fields are released already. Its full count sticks instead - neither this nor emitWeakDecRef
    // changes it again - so the tombstone is never freed (a leak of its block, never a WeakRef left
    // to a freed one).
    void emitWeakIncRef(mlir::Value target)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto wordType = th.getI32Type();
        emitIfMortalWord(target, [&](mlir::Value word, mlir::Value blockPtr) {
            auto mask = emitConstantIndex(loc, wordType, weakCountMask());
            auto count = rewriter.create<LLVM::AndOp>(loc, wordType, word, mask);
            auto full = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, count, mask);
            auto dead = emitHasDeadBit(loc, wordType, word);
            auto added = rewriter.create<LLVM::AddOp>(loc, wordType, word, emitConstantIndex(loc, wordType, 1));
            auto overflown = rewriter.create<LLVM::SelectOp>(
                loc, dead, word, emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL));
            auto newWord = rewriter.create<LLVM::SelectOp>(loc, full, overflown, added);
            rewriter.create<LLVM::StoreOp>(loc, newWord, blockPtr);
        });
    }

    // a WeakRef gone: one weak count less; the last one to a tombstone frees its block. A tombstone
    // whose count is full keeps it (emitWeakIncRef: the count stuck there may be short of the
    // WeakRefs left)
    void emitWeakDecRef(mlir::Value target)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto wordType = th.getI32Type();
        emitIfMortalWord(target, [&](mlir::Value word, mlir::Value blockPtr) {
            auto mask = emitConstantIndex(loc, wordType, weakCountMask());
            auto count = rewriter.create<LLVM::AndOp>(loc, wordType, word, mask);
            auto full = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, count, mask);
            auto stuck = rewriter.create<LLVM::AndOp>(loc, full.getType(), full, emitHasDeadBit(loc, wordType, word));
            auto subtracted = rewriter.create<LLVM::SubOp>(loc, wordType, word, emitConstantIndex(loc, wordType, 1));
            auto newWord = rewriter.create<LLVM::SelectOp>(loc, stuck, word, subtracted);
            rewriter.create<LLVM::StoreOp>(loc, newWord, blockPtr);
            // (a tombstone of a shared block keeps its shared bit: emitFreeOrBury)
            auto lastToTombstone = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                                                 emitWithoutSharedBit(loc, wordType, newWord),
                                                                 emitConstantIndex(loc, wordType, deadBit()));
            emitIfTrueBlock(lastToTombstone, [&]() { emitFreeBlock(target); });
        });
    }

    // has `word` (mortal) the dead bit: a tombstone kept for WeakRefs
    mlir::Value emitHasDeadBit(mlir::Location loc, mlir::Type wordType, mlir::Value word)
    {
        auto deadMask = emitConstantIndex(loc, wordType, deadBit());
        auto deadPart = rewriter.create<LLVM::AndOp>(loc, wordType, word, deadMask);
        return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, deadPart, emitConstantIndex(loc, wordType, 0));
    }

    // `then` when `condition` holds
    void emitIfTrueBlock(mlir::Value condition, llvm::function_ref<void()> then)
    {
        auto loc = op->getLoc();
        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);
        rewriter.setInsertionPointToEnd(thenBlock);
        then();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, condition, thenBlock, continuationBlock);
        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // the end of a class object's release under own: free its block, or keep it as a tombstone while
    // WeakRefs refer to it (its fields are released already). Reached only from the destroy half of
    // emitIfLastReference, so its extra owners are 0: the word is the weak count, with the shared bit
    // when the block is shared. It is read again here, not taken from the release's test: releasing
    // the fields may have dropped a WeakRef to the object itself.
    void emitFreeOrBury(mlir::Value instance)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto wordType = th.getI32Type();
        auto blockPtr = ch.getCountPtr(loc, instance);
        mlir::Value word = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
        auto count = rewriter.create<LLVM::AndOp>(loc, wordType, word, emitConstantIndex(loc, wordType, weakCountMask()));
        auto weaklyReferred = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, count, emitConstantIndex(loc, wordType, 0));

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *buryBlock = rewriter.createBlock(continuationBlock);
        auto *freeBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(buryBlock);
        auto dead = rewriter.create<LLVM::OrOp>(loc, wordType, word, emitConstantIndex(loc, wordType, deadBit()));
        rewriter.create<LLVM::StoreOp>(loc, dead, blockPtr);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(freeBlock);
        emitFreeBlock(instance);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, weaklyReferred, buryBlock, freeBlock);
        rewriter.setInsertionPointToStart(continuationBlock);
    }

  public:
    // is the target of a WeakRef there and alive: not null, and immortal, or mortal and not a tombstone
    mlir::Value emitWeakTargetAliveOrNull(mlir::Value target)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto boolType = th.getLLVMBoolType();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto alive = continuationBlock->addArgument(boolType, loc);
        auto *checkBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(checkBlock);
        auto aliveHere = emitWeakTargetAlive(target);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{aliveHere}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto notNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, target, null);
        auto no = rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 0));
        rewriter.create<LLVM::CondBrOp>(loc, notNull, checkBlock, ValueRange{}, continuationBlock, ValueRange{no});

        rewriter.setInsertionPointToStart(continuationBlock);
        return alive;
    }

    // is the target of a WeakRef alive: immortal, or mortal and not a tombstone
    mlir::Value emitWeakTargetAlive(mlir::Value target)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto wordType = th.getI32Type();
        auto blockPtr = ch.getCountPtr(loc, target);
        mlir::Value word = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
        auto isImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word,
                                                        emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL));
        auto deadBits = rewriter.create<LLVM::AndOp>(loc, wordType, word, emitConstantIndex(loc, wordType, deadBit()));
        auto notDead = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, deadBits, emitConstantIndex(loc, wordType, 0));
        return rewriter.create<LLVM::OrOp>(loc, isImmortal, notDead);
    }

  private:

    void emitFreeBlock(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        const char *helperName = "__tslang_free_block";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
                loc, helperName, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);

            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
            ch.MemoryFree(entryBlock->getArgument(0));

            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

            dropDebugLocations(helper);
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                      ValueRange{payloadPtr});
    }

    // Drops one reference to a block, answering "was that the last one?" - that is, should the
    // caller now destroy the value and free the block.
    //
    // A block marked HEAP_BLOCK_IMMORTAL is neither decremented nor ever the last. That is what
    // lets a string literal, or a `typeof` result pointing into a descriptor, be released like
    // any other string without writing to read-only memory or freeing a static block.
    //
    // A block with the shared bit set (other threads may hold references to it)
    // is decremented with an atomic subtract with release ordering, and the last reference is the
    // one that saw a count of 1 before it: two threads dropping the last two references at once
    // must not both see 1 left, nor both see 0. The thread that frees then takes an acquire fence,
    // so the writes other threads made to the object before giving up their references happen
    // before its destruction. Any other block - the common case, one thread's own - is a plain
    // load, subtract and store, as it always was. Under --atomic-rc every block takes the atomic
    // path, shared bit or not.
    //
    // The first read is a plain load (emitCountLoad says why that is enough). An immortal header
    // is never written again, and a block's shared bit is only ever set, by the one thread that
    // holds the block before any other can reach it, so neither test can be made stale by another
    // thread. Marking a block immortal (emitMarkImmortal) stays a plain
    // write: it is done to globals and keepers before any other thread can reach the block.
    mlir::Value emitDecRef(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        const bool atomicAlways = compileOptions.atomicRefCounts();
        const char *helperName = atomicAlways ? "__tslang_dec_ref_atomic" : "__tslang_dec_ref";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto boolType = th.getLLVMBoolType();
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
                loc, helperName, th.getFunctionType(boolType, {th.getPtrType()}), LLVM::Linkage::Internal);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);

            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);

            auto wordType = th.getI32Type();
            auto blockPtr = ch.getCountPtr(loc, entryBlock->getArgument(0));
            auto count = emitCountLoad(loc, wordType, blockPtr);

            auto *sharedBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *plainBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *lastBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *falseBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());

            rewriter.setInsertionPointToEnd(entryBlock);
            emitBranchOnHeaderWord(loc, wordType, count, atomicAlways, plainBlock, sharedBlock, falseBlock);

            auto one = [&]() {
                return rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 1));
            };

            // shared: the count without the bit was 1 before this thread's subtract
            rewriter.setInsertionPointToStart(sharedBlock);
            auto oldWord = rewriter.create<LLVM::AtomicRMWOp>(loc, LLVM::AtomicBinOp::sub, blockPtr, one(),
                                                              LLVM::AtomicOrdering::release);
            auto oldCount = emitWithoutSharedBit(loc, wordType, oldWord);
            auto wasLastShared = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, oldCount, one());
            rewriter.create<LLVM::CondBrOp>(loc, wasLastShared, lastBlock, falseBlock);

            rewriter.setInsertionPointToStart(lastBlock);
            rewriter.create<LLVM::FenceOp>(loc, LLVM::AtomicOrdering::acquire);
            rewriter.create<LLVM::ReturnOp>(
                loc, ValueRange{rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 1))});

            // this thread's own: the bit is clear, so the word is the count
            rewriter.setInsertionPointToStart(plainBlock);
            if (atomicAlways)
            {
                rewriter.create<LLVM::BrOp>(loc, ValueRange{}, falseBlock);
            }
            else
            {
                auto newCount = rewriter.create<LLVM::SubOp>(loc, wordType, count, one());
                rewriter.create<LLVM::StoreOp>(loc, newCount, blockPtr);
                auto zero = rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 0));
                auto wasLast = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, newCount, zero);
                rewriter.create<LLVM::ReturnOp>(loc, ValueRange{wasLast});
            }

            rewriter.setInsertionPointToStart(falseBlock);
            rewriter.create<LLVM::ReturnOp>(
                loc, ValueRange{rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 0))});

            dropDebugLocations(helper);
        }

        auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{th.getLLVMBoolType()},
                                                    FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                                    ValueRange{payloadPtr});
        return callOp.getResult();
    }

    // Takes one more reference to a block, when there is a block and it is mortal.
    //
    // Skipping an immortal block is not an optimisation: incrementing HEAP_BLOCK_IMMORTAL
    // would turn all-ones into zero, and the next release would read that as "last reference"
    // and free a string literal.
    //
    // A shared block (or any, under --atomic-rc) takes an atomic add. Relaxed ordering is enough:
    // whoever takes a reference already holds one, so the block cannot be freed under it, and
    // nothing else is published by taking a reference. The count never reaches the shared bit,
    // so the add leaves the bit alone.
    void emitIncRef(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        const bool atomicAlways = compileOptions.atomicRefCounts();
        const char *helperName = atomicAlways ? "__tslang_inc_ref_atomic" : "__tslang_inc_ref";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
                loc, helperName, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);

            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);

            auto wordType = th.getI32Type();
            auto payload = entryBlock->getArgument(0);

            auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
            auto isNotNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, payload, nullPtr);

            auto *loadBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *sharedBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *plainBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *returnBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());

            rewriter.setInsertionPointToEnd(entryBlock);
            rewriter.create<LLVM::CondBrOp>(loc, isNotNull, loadBlock, returnBlock);

            rewriter.setInsertionPointToStart(loadBlock);
            auto blockPtr = ch.getCountPtr(loc, payload);
            auto count = emitCountLoad(loc, wordType, blockPtr);
            emitBranchOnHeaderWord(loc, wordType, count, atomicAlways, plainBlock, sharedBlock, returnBlock);

            auto one = [&]() {
                return rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 1));
            };

            rewriter.setInsertionPointToStart(sharedBlock);
            rewriter.create<LLVM::AtomicRMWOp>(loc, LLVM::AtomicBinOp::add, blockPtr, one(),
                                               LLVM::AtomicOrdering::monotonic);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, returnBlock);

            rewriter.setInsertionPointToStart(plainBlock);
            if (!atomicAlways)
            {
                rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::AddOp>(loc, wordType, count, one()),
                                               blockPtr);
            }
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, returnBlock);

            rewriter.setInsertionPointToStart(returnBlock);
            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

            dropDebugLocations(helper);
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                      ValueRange{payloadPtr});
    }

  public:
    // === Extra owners under own (own rc fallback design, sections 1, 2 and 6; Defines.h) ===
    //
    // Separate from emitIncRef and emitDecRef, which count a Shared<T> handle's block the rc way
    // (always atomically under own: compileOptions.atomicRefCounts()). These change the extra-owner
    // field of an own block's word, and leave its weak count, dead bit and shared bit alone.

    // One more owner of the block `payloadPtr` addresses, for a retain --own-fallback=count kept
    // (`__own_counted`). Nothing for a null pointer or an immortal block. A shared block's word is
    // changed by a compare-and-exchange loop, which also sees a word another thread made immortal;
    // any other block's by a plain store. A count that would overflow makes the block immortal.
    void emitExtraIncRef(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        const char *helperName = "__tslang_own_inc_extra";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter,
                loc, helperName, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);
            // one call per kept retain, never inlined: only programs with counted values reach it
            setOutOfLine(helper, /*cold=*/false);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);

            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);

            auto wordType = th.getI32Type();
            auto payload = entryBlock->getArgument(0);
            auto &body = helper.getBody();

            auto *loadBlock = rewriter.createBlock(&body, body.end());
            auto *topBitBlock = rewriter.createBlock(&body, body.end());
            auto *plainBlock = rewriter.createBlock(&body, body.end());
            auto *sharedLoopBlock = rewriter.createBlock(&body, body.end(), {wordType}, {loc});
            auto *casBlock = rewriter.createBlock(&body, body.end());
            auto *returnBlock = rewriter.createBlock(&body, body.end());

            auto immortal = [&]() { return emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL); };
            // the word with one more owner, or immortal when the field is full
            auto incremented = [&](mlir::Value word) -> mlir::Value {
                auto mask = emitConstantIndex(loc, wordType, extraOwnersMask());
                auto extra = rewriter.create<LLVM::AndOp>(loc, wordType, word, mask);
                auto full = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, extra, mask);
                auto added = rewriter.create<LLVM::AddOp>(loc, wordType, word,
                                                          emitConstantIndex(loc, wordType, extraOwnerOne()));
                return rewriter.create<LLVM::SelectOp>(loc, full, immortal(), added);
            };

            rewriter.setInsertionPointToEnd(entryBlock);
            auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
            auto isNotNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, payload, nullPtr);
            rewriter.create<LLVM::CondBrOp>(loc, isNotNull, loadBlock, returnBlock);

            // neither immortal nor shared is a word that is not negative
            rewriter.setInsertionPointToEnd(loadBlock);
            auto blockPtr = ch.getCountPtr(loc, payload);
            mlir::Value word = emitCountLoad(loc, wordType, blockPtr);
            auto isPlain = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, word,
                                                         emitConstantIndex(loc, wordType, 0));
            rewriter.create<LLVM::CondBrOp>(loc, isPlain, plainBlock, topBitBlock);

            rewriter.setInsertionPointToEnd(topBitBlock);
            auto isImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word, immortal());
            rewriter.create<LLVM::CondBrOp>(loc, isImmortal, returnBlock, ValueRange{}, sharedLoopBlock, ValueRange{word});

            rewriter.setInsertionPointToEnd(plainBlock);
            rewriter.create<LLVM::StoreOp>(loc, incremented(word), blockPtr);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, returnBlock);

            // shared: whoever takes an owner holds one, so the block cannot go under it; relaxed
            // ordering is enough, as for emitIncRef
            rewriter.setInsertionPointToEnd(sharedLoopBlock);
            auto seenWord = sharedLoopBlock->getArgument(0);
            auto seenImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, seenWord, immortal());
            rewriter.create<LLVM::CondBrOp>(loc, seenImmortal, returnBlock, casBlock);

            rewriter.setInsertionPointToEnd(casBlock);
            auto exchange = rewriter.create<LLVM::AtomicCmpXchgOp>(loc, blockPtr, seenWord, incremented(seenWord),
                                                                   LLVM::AtomicOrdering::monotonic,
                                                                   LLVM::AtomicOrdering::monotonic);
            mlir::Value current = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{0});
            mlir::Value exchanged = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{1});
            rewriter.create<LLVM::CondBrOp>(loc, exchanged, returnBlock, ValueRange{}, sharedLoopBlock, ValueRange{current});

            rewriter.setInsertionPointToEnd(returnBlock);
            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

            dropDebugLocations(helper);
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                      ValueRange{payloadPtr});
    }

    // `noinline` (and `cold`) on a count helper: LLVM would otherwise inline it at every call site
    static void setOutOfLine(LLVM::LLVMFuncOp helper, bool cold)
    {
        auto *context = helper.getContext();
        llvm::SmallVector<mlir::Attribute> passthrough;
        if (auto existing = helper.getPassthroughAttr())
        {
            passthrough.append(existing.begin(), existing.end());
        }

        passthrough.push_back(mlir::StringAttr::get(context, "noinline"));
        if (cold)
        {
            passthrough.push_back(mlir::StringAttr::get(context, "cold"));
        }

        helper.setPassthroughAttr(mlir::ArrayAttr::get(context, passthrough));
    }

    // An own release of the block `payloadPtr` addresses (not null): should the caller destroy it
    // now? The word 0 - one owner, no WeakRef - is the common case, and is tested here, inline: it is
    // the last owner. An immortal block is never the last, also tested inline. Every other word goes
    // to one helper, called out of line (emitOwnReleaseSlowPath): one with extra owners loses one and
    // is not the last; one with none - WeakRefs only, or shared - is.
    mlir::Value emitOwnReleaseIsLast(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto boolType = th.getLLVMBoolType();
        auto wordType = th.getI32Type();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *mergeBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto isLast = mergeBlock->addArgument(boolType, loc);
        auto *slowBlock = rewriter.createBlock(mergeBlock);
        auto *notOneOwnerBlock = rewriter.createBlock(mergeBlock);

        rewriter.setInsertionPointToEnd(slowBlock);
        auto slowIsLast = emitOwnReleaseSlowPath(payloadPtr);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{slowIsLast}, mergeBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto blockPtr = ch.getCountPtr(loc, payloadPtr);
        auto word = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
        auto isOneOwner = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word,
                                                        emitConstantIndex(loc, wordType, 0));
        auto yes = rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 1));
        rewriter.create<LLVM::CondBrOp>(loc, isOneOwner, mergeBlock, ValueRange{yes}, notOneOwnerBlock, ValueRange{});

        // an immortal block (a literal, a keeper's, a stack object) is never the last: also told here,
        // so that only the counted, weakly referred and shared words call the helper
        rewriter.setInsertionPointToEnd(notOneOwnerBlock);
        auto isImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word,
                                                        emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL));
        auto no = rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 0));
        rewriter.create<LLVM::CondBrOp>(loc, isImmortal, mergeBlock, ValueRange{no}, slowBlock, ValueRange{});

        rewriter.setInsertionPointToStart(mergeBlock);
        return isLast;
    }

  private:
    // The slow path of emitOwnReleaseIsLast, for a word that is not 0: one helper per module. A shared
    // block (design section 6) with extra owners loses one by a compare-and-exchange loop with release
    // ordering, as rc's atomic subtract; with none the caller is the last owner, and takes an acquire
    // fence so that what the other threads wrote before letting go happens before the destruction.
    // A shared block's field is never read from the first plain load: the loop starts from an atomic
    // one.
    mlir::Value emitOwnReleaseSlowPath(mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();
        auto boolType = th.getLLVMBoolType();

        const char *helperName = "__tslang_own_release_slow";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter,
                loc, helperName, th.getFunctionType(boolType, {th.getPtrType()}), LLVM::Linkage::Internal);
            // a counted, weakly referred or shared word (emitOwnReleaseIsLast tells 0 and immortal
            // inline): rare, so one call, kept out of every release
            setOutOfLine(helper, /*cold=*/true);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);

            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);

            auto wordType = th.getI32Type();
            auto &body = helper.getBody();

            auto *topBitBlock = rewriter.createBlock(&body, body.end());
            auto *plainBlock = rewriter.createBlock(&body, body.end());
            auto *decrementBlock = rewriter.createBlock(&body, body.end());
            auto *sharedBlock = rewriter.createBlock(&body, body.end());
            auto *sharedLoopBlock = rewriter.createBlock(&body, body.end(), {wordType}, {loc});
            auto *casBlock = rewriter.createBlock(&body, body.end());
            auto *sharedLastBlock = rewriter.createBlock(&body, body.end());
            auto *trueBlock = rewriter.createBlock(&body, body.end());
            auto *falseBlock = rewriter.createBlock(&body, body.end());

            auto immortal = [&]() { return emitConstantIndex(loc, wordType, HEAP_BLOCK_IMMORTAL); };
            auto extraOf = [&](mlir::Value word) -> mlir::Value {
                return rewriter.create<LLVM::AndOp>(loc, wordType, word,
                                                    emitConstantIndex(loc, wordType, extraOwnersMask()));
            };
            auto isZero = [&](mlir::Value value) -> mlir::Value {
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, value,
                                                     emitConstantIndex(loc, wordType, 0));
            };
            auto decremented = [&](mlir::Value word) -> mlir::Value {
                return rewriter.create<LLVM::SubOp>(loc, wordType, word,
                                                    emitConstantIndex(loc, wordType, extraOwnerOne()));
            };

            rewriter.setInsertionPointToEnd(entryBlock);
            auto blockPtr = ch.getCountPtr(loc, entryBlock->getArgument(0));
            mlir::Value word = emitCountLoad(loc, wordType, blockPtr);
            auto isPlain = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, word,
                                                         emitConstantIndex(loc, wordType, 0));
            rewriter.create<LLVM::CondBrOp>(loc, isPlain, plainBlock, topBitBlock);

            rewriter.setInsertionPointToEnd(topBitBlock);
            auto isImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, word, immortal());
            rewriter.create<LLVM::CondBrOp>(loc, isImmortal, falseBlock, sharedBlock);

            // this thread's own: no extra owner is the last owner (WeakRefs remain)
            rewriter.setInsertionPointToEnd(plainBlock);
            rewriter.create<LLVM::CondBrOp>(loc, isZero(extraOf(word)), trueBlock, decrementBlock);

            rewriter.setInsertionPointToEnd(decrementBlock);
            rewriter.create<LLVM::StoreOp>(loc, decremented(word), blockPtr);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, falseBlock);

            rewriter.setInsertionPointToEnd(sharedBlock);
            auto atomicWord = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr, HEAP_BLOCK_WORD_BITS / 8,
                                                            /*isVolatile=*/false,
                                                            /*isNonTemporal=*/false, /*isInvariant=*/false,
                                                            /*isInvariantGroup=*/false, LLVM::AtomicOrdering::monotonic);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{atomicWord}, sharedLoopBlock);

            // a word another thread made immortal (an overflow) is left alone too
            rewriter.setInsertionPointToEnd(sharedLoopBlock);
            auto seenWord = sharedLoopBlock->getArgument(0);
            auto seenImmortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, seenWord, immortal());
            auto *notImmortalBlock = rewriter.createBlock(casBlock);
            rewriter.setInsertionPointToEnd(sharedLoopBlock);
            rewriter.create<LLVM::CondBrOp>(loc, seenImmortal, falseBlock, notImmortalBlock);

            rewriter.setInsertionPointToEnd(notImmortalBlock);
            rewriter.create<LLVM::CondBrOp>(loc, isZero(extraOf(seenWord)), sharedLastBlock, casBlock);

            rewriter.setInsertionPointToEnd(casBlock);
            auto exchange = rewriter.create<LLVM::AtomicCmpXchgOp>(loc, blockPtr, seenWord, decremented(seenWord),
                                                                   LLVM::AtomicOrdering::release,
                                                                   LLVM::AtomicOrdering::monotonic);
            mlir::Value current = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{0});
            mlir::Value exchanged = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{1});
            rewriter.create<LLVM::CondBrOp>(loc, exchanged, falseBlock, ValueRange{}, sharedLoopBlock, ValueRange{current});

            rewriter.setInsertionPointToEnd(sharedLastBlock);
            rewriter.create<LLVM::FenceOp>(loc, LLVM::AtomicOrdering::acquire);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, trueBlock);

            rewriter.setInsertionPointToEnd(trueBlock);
            rewriter.create<LLVM::ReturnOp>(
                loc, ValueRange{rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 1))});

            rewriter.setInsertionPointToEnd(falseBlock);
            rewriter.create<LLVM::ReturnOp>(
                loc, ValueRange{rewriter.create<LLVM::ConstantOp>(loc, boolType, rewriter.getIntegerAttr(boolType, 0))});

            dropDebugLocations(helper);
        }

        auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{boolType},
                                                    FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                                    ValueRange{payloadPtr});
        return callOp.getResult();
    }

    // The read of a block's header word by the count helpers. A plain load, though a shared block's
    // word may be changing under other threads' atomic adds and subtracts: all the helpers decide
    // from it is which kind of block this is, and that cannot change under them. A word only this
    // thread holds is written by this thread alone; a shared block's top bit is never cleared, and
    // an immortal word never written, so either reads negative whatever the count does. The count
    // of a shared block is never taken from this read - its atomic subtract returns its own. An
    // atomic load would say the same, but it keeps LLVM from cancelling a retain against the
    // release that follows it on a block this thread holds, which is most of what reference
    // counting costs in a hot loop (the ray tracer: 4.5% over the counts before blocks could be
    // shared, 7% with an atomic load here).
    mlir::Value emitCountLoad(mlir::Location loc, mlir::Type wordType, mlir::Value blockPtr)
    {
        return rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
    }

    // The shared bit of a block's header word: the top bit (Defines.h, beside HEAP_BLOCK_IMMORTAL).
    // A count never grows into it, and HEAP_BLOCK_IMMORTAL (all ones) has it set too - which is why
    // every helper tests for immortal first.
    mlir::Value emitSharedBitConstant(mlir::Location loc, mlir::Type wordType)
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        return rewriter.create<LLVM::ConstantOp>(
            loc, wordType, rewriter.getIntegerAttr(wordType, llvm::APInt::getOneBitSet(bits, bits - 1)));
    }

    // Ends the current block with the three-way branch of the count helpers on a header word:
    // `plainBlock` for a block only this thread holds, `sharedBlock` for a shared one, and
    // `immortalBlock` for an immortal one. The shared bit is the word's top bit, which
    // HEAP_BLOCK_IMMORTAL has set as well, so one signed test - the word is not negative - is all
    // the common case pays, as it paid one test for immortal before blocks could be shared. Under
    // --atomic-rc every mortal block is treated as shared.
    void emitBranchOnHeaderWord(mlir::Location loc, mlir::Type wordType, mlir::Value word, bool atomicAlways,
                                mlir::Block *plainBlock, mlir::Block *sharedBlock, mlir::Block *immortalBlock)
    {
        auto immortal = rewriter.create<LLVM::ConstantOp>(
            loc, wordType, rewriter.getIntegerAttr(wordType, HEAP_BLOCK_IMMORTAL));
        auto isMortal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, word, immortal);
        if (atomicAlways)
        {
            rewriter.create<LLVM::CondBrOp>(loc, isMortal, sharedBlock, immortalBlock);
            return;
        }

        auto zero = rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 0));
        auto isPlain = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, word, zero);

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *topBitBlock = rewriter.createBlock(currentBlock->getParent(), std::next(currentBlock->getIterator()));
        rewriter.create<LLVM::CondBrOp>(loc, isMortal, sharedBlock, immortalBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, isPlain, plainBlock, topBitBlock);
    }

    // The count a header word holds, without the shared bit.
    mlir::Value emitWithoutSharedBit(mlir::Location loc, mlir::Type wordType, mlir::Value word)
    {
        constexpr unsigned bits = HEAP_BLOCK_WORD_BITS;
        auto mask = rewriter.create<LLVM::ConstantOp>(
            loc, wordType, rewriter.getIntegerAttr(wordType, llvm::APInt::getLowBitsSet(bits, bits - 1)));
        return rewriter.create<LLVM::AndOp>(loc, wordType, word, mask);
    }

    // Is this block mortal - that is, not HEAP_BLOCK_IMMORTAL? Inline rather than a helper: it
    // is one load and one compare. (A release under own tests the word against 0 instead:
    // emitOwnReleaseIsLast.)
    mlir::Value emitIsMortal(mlir::Value payloadPtr)
    {
        TypeConverterHelper tch(typeConverter);
        TypeHelper th(rewriter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();

        auto wordType = th.getI32Type();
        auto blockPtr = ch.getCountPtr(loc, payloadPtr);
        auto header = rewriter.create<LLVM::LoadOp>(loc, wordType, blockPtr);
        auto immortal = rewriter.create<LLVM::ConstantOp>(
            loc, wordType, rewriter.getIntegerAttr(wordType, HEAP_BLOCK_IMMORTAL));
        return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, header, immortal);
    }

    // Runs `thenBody` -- the destroy half: release what the value owns, then free it -- only
    // when `payloadPtr` is non-null and the reference being dropped was the last one. Under
    // own an owner is giving the block up: it goes when its word is 0 (one owner), and otherwise
    // when it is not immortal and has no extra owners left to lose one (emitOwnReleaseIsLast). A
    // `counted` block - a Shared<T> handle's (own spec 23.2) - is counted the rc way under own too.
    void emitIfLastReference(mlir::Value payloadPtr, llvm::function_ref<void()> thenBody, bool counted = false)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);
        auto *decBlock = rewriter.createBlock(thenBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        thenBody();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(decBlock);
        auto wasLast = compileOptions.memoryModel == MemoryModelOwn && !counted ? emitOwnReleaseIsLast(payloadPtr)
                                                                               : emitDecRef(payloadPtr);
        rewriter.create<LLVM::CondBrOp>(loc, wasLast, thenBlock, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto isNotNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, payloadPtr, nullPtr);
        rewriter.create<LLVM::CondBrOp>(loc, isNotNull, decBlock, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // Runs `thenBody` only when `ptrValue` is not null, and leaves the insertion point on the
    // continuation.
    void emitIfNonNull(mlir::Value ptrValue, llvm::function_ref<void()> thenBody)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        thenBody();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto isNotNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, ptrValue, nullPtr);
        rewriter.create<LLVM::CondBrOp>(loc, isNotNull, thenBlock, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    void emitIfTrue(mlir::Value condition, llvm::function_ref<void()> thenBody)
    {
        auto loc = op->getLoc();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        thenBody();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, condition, thenBlock, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

  public:
    // The member of a union of classes (MLIRTypeHelper::isClassesOnlyUnion) the object `objectValue` is, as an
    // i32: null's when it is null, else the first class - a subclass before its bases - its `.instanceOf` says
    // it is one of (getOrCreateClassUnionMemberRoutine).
    mlir::Value classUnionMemberIndex(mlir_ts::UnionType unionType, mlir::Value objectValue)
    {
        auto loc = op->getLoc();
        auto name = getOrCreateClassUnionMemberRoutine(unionType);
        auto parentModule = op->getParentOfType<ModuleOp>();
        auto funcOp = LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name);
        auto callOp = rewriter.create<LLVM::CallOp>(loc, funcOp, ValueRange{objectValue});
        return callOp.getResult();
    }

    std::string getOrCreateClassUnionMemberRoutine(mlir_ts::UnionType unionType)
    {
        std::stringstream nameStream;
        nameStream << "tsunm_" << MLIRHelper::hashOfType(unionType);
        auto name = nameStream.str();

        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto i32Type = th.getI32Type();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter,
            loc, name, th.getFunctionType(i32Type, {ptrTy}), LLVM::Linkage::Internal);
        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        auto object = entryBlock->getArgument(0);

        auto indexOf = [&](mlir::Type type) {
            auto types = unionType.getTypes();
            auto it = llvm::find(types, type);
            return it == types.end() ? -1 : (int32_t)(it - types.begin());
        };

        auto returnIndex = [&](int32_t index) {
            auto value = rewriter.create<LLVM::ConstantOp>(loc, i32Type, rewriter.getI32IntegerAttr(index));
            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{value});
        };

        // a subclass before its bases: an object of C extending B is a B too
        llvm::SmallVector<mlir_ts::ClassType> classes;
        for (auto member : unionType.getTypes())
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(member))
            {
                classes.push_back(classType);
            }
        }

        // (how many bases each has, CLASS_BASES_ATTR_NAME)
        auto bases = parentModule->getAttrOfType<mlir::ArrayAttr>(CLASS_BASES_ATTR_NAME);
        auto depthOf = [&](mlir_ts::ClassType classType) {
            auto depth = 0;
            for (auto found = true; found && bases && depth < 64;)
            {
                found = false;
                for (auto entry : bases.getAsRange<mlir::ArrayAttr>())
                {
                    auto sub = dyn_cast<mlir_ts::ClassType>(cast<mlir::TypeAttr>(entry[0]).getValue());
                    auto base = dyn_cast<mlir_ts::ClassType>(cast<mlir::TypeAttr>(entry[1]).getValue());
                    if (sub && base && sub.getName() == classType.getName())
                    {
                        classType = base;
                        depth++;
                        found = true;
                        break;
                    }
                }
            }

            return depth;
        };
        std::stable_sort(classes.begin(), classes.end(),
                         [&](mlir_ts::ClassType a, mlir_ts::ClassType b) { return depthOf(a) > depthOf(b); });

        // null: null's index, or none
        rewriter.setInsertionPointToStart(entryBlock);
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, ptrTy);
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, object, nullPtr);
        auto *nullBlock = rewriter.createBlock(&funcOp.getBody(), funcOp.getBody().end());
        rewriter.setInsertionPointToEnd(nullBlock);
        returnIndex(indexOf(mlir_ts::NullType::get(rewriter.getContext())));

        auto *askBlock = rewriter.createBlock(&funcOp.getBody(), funcOp.getBody().end());
        rewriter.setInsertionPointToEnd(entryBlock);
        rewriter.create<LLVM::CondBrOp>(loc, isNull, nullBlock, askBlock);

        // each class asked in turn through the object's vtable: its `.instanceOf` (CLASS_VTABLE_INSTANCEOF_SLOT)
        // given the class's rtti, its full name (mlirGenCustomRTTI)
        auto *current = askBlock;
        for (auto classType : classes)
        {
            rewriter.setInsertionPointToEnd(current);
            auto vtable = rewriter.create<LLVM::LoadOp>(loc, ptrTy, object);
            auto slot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, ptrTy, vtable,
                                                     ArrayRef<LLVM::GEPArg>{CLASS_VTABLE_INSTANCEOF_SLOT});
            auto instanceOf = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slot);
            auto rtti = ch.getOrCreateGlobalString(classType.getName().getValue().str());
            mlir::SmallVector<mlir::Value> ops{instanceOf, object, rtti};
            auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{th.getLLVMBoolType()}, ops);
            callOp.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
            callOp.setOpBundleSizes({});

            auto *foundBlock = rewriter.createBlock(&funcOp.getBody(), funcOp.getBody().end());
            rewriter.setInsertionPointToEnd(foundBlock);
            returnIndex(indexOf(classType));

            auto *nextBlock = rewriter.createBlock(&funcOp.getBody(), funcOp.getBody().end());
            rewriter.setInsertionPointToEnd(current);
            rewriter.create<LLVM::CondBrOp>(loc, callOp.getResult(), foundBlock, nextBlock);
            current = nextBlock;
        }

        // none says so (a class this module was never told of): the first, as a field of the union was read
        rewriter.setInsertionPointToEnd(current);
        returnIndex(indexOf(classes.front()));

        dropDebugLocations(funcOp);
        return name;
    }

  private:
    // Shapes told apart by their first field have no tag (DiscriminatedUnionLogic): `body` of the member the
    // field at `slotPtr` names, the value being that member's bytes there; a union of classes likewise, of the
    // class the object says it is (classUnionMemberIndex). False for any other union.
    bool forDiscriminatedMember(mlir::Location loc, mlir_ts::UnionType unionType, mlir::Value slotPtr,
                                llvm::function_ref<void(mlir::Type)> body)
    {
        auto classes = MLIRTypeHelper::isClassesOnlyUnion(unionType, op);
        if (!classes && !MLIRTypeHelper::isFirstFieldDiscriminatedUnion(unionType))
        {
            return false;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        DiscriminatedUnionLogic dul(op, rewriter, tch, loc, compileOptions);
        auto index = classes
            ? classUnionMemberIndex(unionType, rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), slotPtr).getResult())
            : dul.memberIndex(unionType, slotPtr);
        for (auto [memberIndex, member] : llvm::enumerate(unionType.getTypes()))
        {
            auto thisIndex = rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr((int32_t)memberIndex));
            auto isMember = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, index, thisIndex);
            if (isa<mlir_ts::NullType>(member))
            {
                continue;
            }

            emitIfTrue(isMember, [&]() { body(member); });
        }

        return true;
    }

    // The classes of this module that extend `classType`, at any depth (CLASS_BASES_ATTR_NAME), each with
    // its vtable in the module.
    llvm::SmallVector<mlir_ts::ClassType> subclassesOf(mlir_ts::ClassType classType)
    {
        llvm::SmallVector<mlir_ts::ClassType> found;
        auto module = op->getParentOfType<ModuleOp>();
        auto bases = module ? module->getAttrOfType<mlir::ArrayAttr>(CLASS_BASES_ATTR_NAME) : mlir::ArrayAttr();
        if (!bases)
        {
            return found;
        }

        llvm::SmallVector<mlir_ts::ClassType> work{classType};
        while (!work.empty())
        {
            auto current = work.pop_back_val();
            for (auto entry : bases.getAsRange<mlir::ArrayAttr>())
            {
                auto sub = dyn_cast<mlir_ts::ClassType>(cast<mlir::TypeAttr>(entry[0]).getValue());
                auto base = dyn_cast<mlir_ts::ClassType>(cast<mlir::TypeAttr>(entry[1]).getValue());
                if (!sub || !base || base.getName() != current.getName() ||
                    llvm::any_of(found, [&](mlir_ts::ClassType known) { return known.getName() == sub.getName(); }))
                {
                    continue;
                }

                found.push_back(sub);
                work.push_back(sub);
            }
        }

        // only a class whose vtable this module defines can be told by it: an imported class's is a
        // declaration of another module's global, which that module need not export (a shared library's
        // `M.B..vtbl` left the program's link with an undefined dllimport)
        llvm::erase_if(found, [&](mlir_ts::ClassType sub) {
            // (a declaration: external, with neither a value nor an initializer; `value` is an inherent
            // attribute, which `hasAttr` does not see)
            auto *vtable = LLVMGlobalsIndex::lookupSymbolIn(compileOptions, module, vtableNameOf(sub));
            auto defined = false;
            if (auto globalOp = mlir::dyn_cast_or_null<mlir_ts::GlobalOp>(vtable))
            {
                defined = globalOp.getLinkage() != LLVM::Linkage::External || globalOp.getValue().has_value() ||
                          !globalOp.getInitializerRegion().empty();
            }
            else if (auto llvmGlobalOp = mlir::dyn_cast_or_null<LLVM::GlobalOp>(vtable))
            {
                defined = llvmGlobalOp.getLinkage() != LLVM::Linkage::External || llvmGlobalOp.getValueOrNull() ||
                          !llvmGlobalOp.getInitializerRegion().empty();
            }

            return !defined;
        });
        return found;
    }

    static std::string vtableNameOf(mlir_ts::ClassType classType)
    {
        return (classType.getName().getValue() + "." VTABLE_NAME).str();
    }

    // What an object of `classType` holds, given back - or, when it is of a subclass the module made (its
    // vtable, the object's first word, is that class's), what the subclass's fields hold too: a base's
    // routine is what releases an object kept in a slot of the base's type (`const v: V = new V2()`).
    void releaseClassFields(mlir_ts::ClassType classType, mlir::Value instanceValue)
    {
        // (a base of a class in CLASS_BASES_ATTR_NAME has a vtable, the first word of its objects, even
        // where its own vtable was dropped for no object of it being made)
        auto subclasses = subclassesOf(classType);
        if (subclasses.empty())
        {
            releaseFields(classType.getStorageType(), instanceValue);
            return;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto vtable = rewriter.create<LLVM::LoadOp>(loc, ptrTy, instanceValue);

        // one block after all the tests, each test's body branching to it
        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        rewriter.setInsertionPointToEnd(currentBlock);
        for (auto sub : subclasses)
        {
            auto *thenBlock = rewriter.createBlock(continuationBlock);
            auto *elseBlock = rewriter.createBlock(continuationBlock);

            rewriter.setInsertionPointToEnd(thenBlock);
            releaseFields(sub.getStorageType(), instanceValue);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

            rewriter.setInsertionPointToEnd(currentBlock);
            auto subVTable = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, vtableNameOf(sub));
            auto isSub = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, vtable, subVTable);
            rewriter.create<LLVM::CondBrOp>(loc, isSub, thenBlock, elseBlock);

            currentBlock = elseBlock;
            rewriter.setInsertionPointToEnd(currentBlock);
        }

        // of the class itself, or of one the module does not know
        releaseFields(classType.getStorageType(), instanceValue);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);
        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // Calls the release routine of `type` on `slotPtr`, if it has one.
    void releaseSlot(mlir::Type type, mlir::Value slotPtr)
    {
        auto routineName = getOrCreateReleaseRoutine(type);
        if (routineName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{},
                                      FlatSymbolRefAttr::get(rewriter.getContext(), routineName), ValueRange{slotPtr});
    }

    // Releases each field a record-shaped value owns. `basePtr` addresses the record itself. With
    // `nullReleased`, each field released is then zeroed. `left` names fields a borrowing record's box
    // does not own (own spec 32): their values are someone else's.
    // With `from`, only the fields at or past that offset (the rest of an object).
    // `ofObject`: basePtr is the object whose fields they are (emitIfNotBoundTo)
    void releaseFields(mlir::Type recordType, mlir::Value basePtr, bool nullReleased = false,
                       ArrayRef<int32_t> left = {}, mlir::Value from = {}, bool ofObject = false)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto llvmRecordType = tch.convertType(recordType);
        auto borrowing = borrowingFieldsOf(recordType);
        auto yielded = fieldsOf(OWN_YIELDED_FIELDS_ATTR_NAME, recordType);

        for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(recordType)))
        {
            // ...but for an object literal's `.captured` box that borrows its copies (own spec 68): the
            // box is the record's, what it holds is not
            auto leftBox = mlir::dyn_cast<mlir_ts::RefType>(fieldType);
            if (llvm::is_contained(left, static_cast<int32_t>(index)) &&
                !(leftBox && isa<mlir_ts::TupleType>(leftBox.getElementType())))
            {
                continue;
            }

            // a generator's local that only yields: what it held went to the caller
            if (llvm::is_contained(yielded, static_cast<int32_t>(index)))
            {
                continue;
            }

            // a field of a generator's state object that borrows from the generator's arguments:
            // nothing to give back, but for the `.captured` box itself, whose cells are the state's
            auto borrows = llvm::is_contained(borrowing, static_cast<int32_t>(index));
            if (borrows && (borrowing.front() != static_cast<int32_t>(index) || !isa<mlir_ts::RefType>(fieldType)))
            {
                continue;
            }

            // A field holding a `ref` to a tuple is a capture box - the `.captured` field of an
            // object literal with methods, or of the state object a generator becomes - and it is
            // the one field an object owns that the generic routines cannot see, because a
            // reference into storage is not ownership anywhere else in the compiler. It gets the
            // same treatment a closure's `this` gets (§9.33): give back the cells it holds, then
            // free the box. Without it the box and every cell under it outlive the object that was
            // their only owner, which is a generator's parameter leaking once per call (§9.52).
            //
            // Nothing else produces a `ref<tuple<..>>` field: `ref` is not spellable in the
            // language, so this shape is the compiler's own and always means a capture box.
            auto routineName = std::string();
            if (auto refFieldType = dyn_cast<mlir_ts::RefType>(fieldType))
            {
                if (isa<mlir_ts::TupleType>(refFieldType.getElementType()))
                {
                    routineName = llvm::is_contained(left, static_cast<int32_t>(index))
                                      ? getOrCreateCaptureBoxFreeRoutine(refFieldType)
                                  : borrows ? getOrCreateCaptureBoxCellsRoutine(refFieldType)
                                            : getOrCreateCaptureBoxReleaseRoutine(refFieldType);
                }
            }
            else
            {
                routineName = getOrCreateReleaseRoutine(fieldType);
            }

            if (routineName.empty())
            {
                continue;
            }

            emitIfFieldFrom(recordType, static_cast<int32_t>(index), from, [&]() {
                auto fieldPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmRecordType, basePtr,
                                                             ArrayRef<LLVM::GEPArg>{0, (int32_t)index});
                emitIfNotBoundTo(ofObject ? basePtr : mlir::Value(), fieldType, fieldPtr, [&]() {
                    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), routineName),
                                                  ValueRange{fieldPtr});
                });
                if (nullReleased)
                {
                    auto llvmFieldType = tch.convertType(fieldType);
                    rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, llvmFieldType), fieldPtr);
                }
            });
        }
    }

    // Reads the release routine out of the descriptor `tagValue` names and calls it on
    // `valueSlotPtr`, when the descriptor has one. This is the payoff of tags pointing into
    // descriptors: a value whose type is only known at run time can still be released.
    // `isInBox`: the value is in a block of the heap, so its address given to a call costs nothing
    void releaseViaDescriptor(mlir::Value tagValue, mlir::Value valueSlotPtr, bool isInBox = false)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        TypeDescriptorLogic tdl(rewriter, tch, op->getLoc(), compileOptions);

        auto loc = op->getLoc();

        auto recordPtr = tdl.getRecordPtrFromTag(tagValue);
        auto releasePtrSlot =
            rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(),
                                         TypeDescriptorLogic::getRecordType(rewriter),
                                         recordPtr, ArrayRef<LLVM::GEPArg>{0, TYPE_DESCR_RELEASE});
        auto releaseFn = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), releasePtrSlot);

        emitIfNonNull(releaseFn, [&]() {
            if (isInBox)
            {
                emitCallOfRelease(releaseFn, valueSlotPtr);
            }
            else
            {
                emitIndirectCall(releaseFn, valueSlotPtr);
            }
        });
    }

    void emitIndirectCall(mlir::Value routine, mlir::Value slotPtr)
    {
        // callee pointer is operand #0, the rest are call arguments, and AttrSizedOperandSegments needs
        // that split set explicitly
        mlir::SmallVector<mlir::Value> ops{routine, slotPtr};
        auto callOp = rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{}, ops);
        callOp.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
        callOp.setOpBundleSizes({});
    }

    // `releaseFn(slotPtr)`, in a function of its own that is never inlined: LLVM makes the call a compare and a direct,
    // inlined call for each of the routines there are, and an `any`'s release would be too large to be inlined itself in
    // a program that has classes. Inlined, the box of a number that nothing keeps goes away (#2451).
    void emitCallOfRelease(mlir::Value releaseFn, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        const char *helperName = "__tslang_call_release";
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, helperName))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter,
                loc, helperName, th.getFunctionType(th.getVoidType(), {th.getPtrType(), th.getPtrType()}), LLVM::Linkage::Internal);
            setOutOfLine(helper, /*cold=*/false);

            auto *entryBlock = helper.addEntryBlock(rewriter);
            rewriter.setInsertionPointToStart(entryBlock);
            emitIndirectCall(entryBlock->getArgument(0), entryBlock->getArgument(1));
            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});
            dropDebugLocations(helper);
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), helperName),
                                      ValueRange{releaseFn, slotPtr});
    }

    // Both directions for a value shaped { .., this, type } - an interface, and a bound or
    // hybrid function. They differ only in which descriptor slot they read: load the tag beside
    // `this`, and hand the address of the `this` field to the concrete type's own routine. That
    // address is what the routine wants either way - a release or retain routine takes the
    // storage holding a value, and the second field is exactly the storage holding the class,
    // object or capture-box reference.
    //
    // The tag is checked before anything reads through it: getRecordPtrFromTag walks backwards
    // from the tag to the record, so a null tag would be dereferenced, not skipped, by the
    // null check inside releaseViaDescriptor. A null tag is the ordinary case for a function
    // value that is not a closure, so this is not a corner.
    void releaseViaTagBesideThis(mlir::Type type, mlir::Value slotPtr, int32_t tagIndex, bool retaining)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmType = tch.convertType(type);

        auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                    ArrayRef<LLVM::GEPArg>{0, tagIndex});
        auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
        auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                     ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});

        emitIfNonNull(tagValue, [&]() {
            if (retaining)
            {
                retainViaDescriptor(tagValue, thisSlot);
            }
            else
            {
                releaseViaDescriptor(tagValue, thisSlot);
            }
        });
    }

    // An interface is { vtable, this }, and the tag of what `this` points at is the vtable's first
    // slot (INTERFACE_VTABLE_TYPE_SLOT). Zeroed storage has no vtable, and a null interface's vtable
    // a null tag: both release nothing.
    void releaseViaInterfaceTag(mlir::Type type, mlir::Value slotPtr, bool retaining)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmType = tch.convertType(type);

        auto vtableSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                       ArrayRef<LLVM::GEPArg>{0, DATA_VALUE_INDEX});
        auto vtableValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, vtableSlot);
        auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                     ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});

        emitIfNonNull(vtableValue, [&]() {
            auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, ptrTy, vtableValue,
                                                        ArrayRef<LLVM::GEPArg>{INTERFACE_VTABLE_TYPE_SLOT});
            auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
            emitIfNonNull(tagValue, [&]() {
                // Under rc what an interface holds is nearly always a class or object instance, a
                // block counted the plain way, and then the count is changed here rather than through
                // the descriptor's routine: an indirect call LLVM can neither inline nor cancel
                // against its pair. The ray tracer's `Intersection { thing }` was retained and
                // released through it on every hit.
                if (!compileOptions.isRefCounted())
                {
                    if (retaining)
                    {
                        retainViaDescriptor(tagValue, thisSlot);
                    }
                    else
                    {
                        releaseViaDescriptor(tagValue, thisSlot);
                    }

                    return;
                }

                auto isPlain = interfaceThisIsPlainBlock(tagValue);
                emitIfElse(
                    isPlain,
                    [&]() {
                        auto thisValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, thisSlot);
                        if (retaining)
                        {
                            emitIncRef(thisValue);
                        }
                        else
                        {
                            emitReleasePlainBlock(tagValue, thisValue);
                        }
                    },
                    [&]() {
                        if (retaining)
                        {
                            retainViaDescriptor(tagValue, copyToSlot(rewriter.create<LLVM::LoadOp>(loc, ptrTy, thisSlot)));
                        }
                        else
                        {
                            releaseViaDescriptor(tagValue, copyToSlot(rewriter.create<LLVM::LoadOp>(loc, ptrTy, thisSlot)));
                        }
                    });
            });
        });
    }

    // Does the descriptor `tagValue` points at retain with PLAIN_BLOCK_RETAIN_ROUTINE - is what its
    // type's values point at a block counted the plain way (isPlainBlockType)? The release routine of
    // such a type is "drop one reference, and destroy and free the block when it was the last"
    // (buildBody), so emitReleasePlainBlock can drop one that is not the last itself.
    mlir::Value interfaceThisIsPlainBlock(mlir::Value tagValue)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        TypeDescriptorLogic tdl(rewriter, tch, op->getLoc(), compileOptions);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        ensurePlainBlockRetainRoutine();

        auto recordPtr = tdl.getRecordPtrFromTag(tagValue);
        auto retainPtrSlot =
            rewriter.create<LLVM::GEPOp>(loc, ptrTy, TypeDescriptorLogic::getRecordType(rewriter),
                                         recordPtr, ArrayRef<LLVM::GEPArg>{0, TYPE_DESCR_RETAIN});
        auto retainFn = rewriter.create<LLVM::LoadOp>(loc, ptrTy, retainPtrSlot);
        auto plainRetain = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, PLAIN_BLOCK_RETAIN_ROUTINE);
        return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, retainFn, plainRetain);
    }

    void ensurePlainBlockRetainRoutine()
    {
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, PLAIN_BLOCK_RETAIN_ROUTINE))
        {
            return;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, PLAIN_BLOCK_RETAIN_ROUTINE, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);
        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);
        emitIncRef(rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), entryBlock->getArgument(0)));
        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});
        dropDebugLocations(funcOp);
    }

    // Drops one reference to `payloadPtr`, a block counted the plain way whose type's descriptor is
    // `tagValue`: a reference that is not the block's last, on a block only this thread holds, is a
    // decrement here; the last one, a shared or an immortal block, or any block under --atomic-rc goes
    // to the descriptor's release routine, which decides the same thing again and destroys the block
    // when it has to.
    void emitReleasePlainBlock(mlir::Value tagValue, mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);

        auto loc = op->getLoc();
        auto wordType = th.getI32Type();

        emitIfNonNull(payloadPtr, [&]() {
            if (compileOptions.atomicRefCounts())
            {
                releaseViaDescriptor(tagValue, copyToSlot(payloadPtr));
                return;
            }

            auto blockPtr = ch.getCountPtr(loc, payloadPtr);
            auto count = emitCountLoad(loc, wordType, blockPtr);
            auto one = rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 1));
            // a shared or an immortal word is negative, and so is not greater than one
            auto notLast = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, count, one);
            emitIfElse(
                notLast,
                [&]() {
                    rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::SubOp>(loc, wordType, count, one),
                                                   blockPtr);
                },
                [&]() { releaseViaDescriptor(tagValue, copyToSlot(payloadPtr)); });
        });
    }

    // A slot of its own holding `value`, for a routine that takes the storage of a value: given the
    // address of a field instead, a value a function keeps in registers would be spilled whole to
    // the stack around the call. The alloca goes to the entry block of the function being built.
    mlir::Value copyToSlot(mlir::Value value)
    {
        TypeHelper th(rewriter);
        auto loc = op->getLoc();

        mlir::Value slot;
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            auto *entryBlock = &rewriter.getInsertionBlock()->getParent()->front();
            rewriter.setInsertionPointToStart(entryBlock);
            auto count = rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr(1));
            slot = rewriter.create<LLVM::AllocaOp>(loc, th.getPtrType(), value.getType(), count);
        }

        rewriter.create<LLVM::StoreOp>(loc, value, slot);
        return slot;
    }

    // Runs `thenBody` when `condition` holds and `elseBody` when it does not, and leaves the insertion
    // point on the continuation.
    void emitIfElse(mlir::Value condition, llvm::function_ref<void()> thenBody, llvm::function_ref<void()> elseBody)
    {
        auto loc = op->getLoc();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);
        auto *elseBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        thenBody();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(elseBlock);
        elseBody();
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, condition, thenBlock, elseBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // Body of the capture-box routines: they take the storage holding the box pointer, like
    // every other routine, so each begins by loading the box out of it. A box that holds nothing
    // of its own frees the block and stops there.
    std::string buildCaptureBoxRoutine(mlir_ts::RefType captureRefType, StringRef prefix, bool retaining,
                                       bool holdsNothing = false, bool borrowsContents = false)
    {
        std::stringstream nameStream;
        nameStream << prefix.str() << MLIRHelper::hashOfType(captureRefType);
        auto name = nameStream.str();

        auto parentModule = op->getParentOfType<ModuleOp>();
        if (LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return name;
        }

        TypeHelper th(rewriter);
        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
            loc, name, th.getFunctionType(th.getVoidType(), {ptrTy}), LLVM::Linkage::Internal);

        auto *entryBlock = funcOp.addEntryBlock(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);

        auto boxValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, entryBlock->getArgument(0));
        if (retaining)
        {
            emitIncRef(boxValue);
        }
        else
        {
            emitIfLastReference(boxValue, [&]() {
                if (!holdsNothing)
                {
                    releaseCapturedFields(captureRefType.getElementType(), boxValue, borrowsContents);
                }

                emitFreeBlock(boxValue);
            });
        }

        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

        dropDebugLocations(funcOp);
        return name;
    }

    // Gives back what a dying box holds: one owner of each captured cell, and the contents of
    // each field captured by value. A box that borrows its contents frees its cells only.
    void releaseCapturedFields(mlir::Type tupleType, mlir::Value boxPtr, bool borrowsContents = false)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmTupleType = tch.convertType(tupleType);
        auto captureTupleType = dyn_cast<mlir_ts::TupleType>(tupleType);

        for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(tupleType)))
        {
            auto refFieldType = dyn_cast<mlir_ts::RefType>(fieldType);
            if (!refFieldType && (borrowsContents || !ownsHeapMemory(fieldType)))
            {
                continue;
            }

            // `this` of a @value class's constructor is captured by reference, but its storage is
            // the slot `new` made in the caller's frame, not a cell: the box borrows it and gives
            // nothing back for it
            if (captureTupleType &&
                MLIRTypeHelper::isValueConstructorThisCapture(captureTupleType.getFields()[index].id, fieldType))
            {
                continue;
            }

            // nor does it for a generator's variable, a field of the generator object
            // (GENERATOR_FIELD_CAPTURE_SUFFIX)
            if (captureTupleType &&
                MLIRTypeHelper::isGeneratorFieldCapture(captureTupleType.getFields()[index].id, fieldType))
            {
                continue;
            }

            auto fieldPtr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmTupleType, boxPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, (int32_t)index});
            if (refFieldType)
            {
                // the field holds the cell's address, so the cell is one load further in
                emitReleaseCell(refFieldType.getElementType(), rewriter.create<LLVM::LoadOp>(loc, ptrTy, fieldPtr),
                                borrowsContents);
            }
            else
            {
                releaseSlot(fieldType, fieldPtr);
            }
        }
    }

    // Under own, the fields of a generator's state object that borrow (OWN_BORROWING_FIELDS_ATTR_NAME),
    // the `.captured` box's first; empty for any other record or model.
    llvm::SmallVector<int32_t> borrowingFieldsOf(mlir::Type recordType)
    {
        return fieldsOf(OWN_BORROWING_FIELDS_ATTR_NAME, recordType);
    }

    // Under own, the fields a module attribute of [[type, [field...]], ...] lists for this record.
    llvm::SmallVector<int32_t> fieldsOf(llvm::StringRef attrName, mlir::Type recordType)
    {
        llvm::SmallVector<int32_t> fields;
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return fields;
        }

        if (auto storageType = dyn_cast<mlir_ts::ObjectStorageType>(recordType))
        {
            recordType = mlir_ts::TupleType::get(rewriter.getContext(), storageType.getFields());
        }

        auto parentModule = op->getParentOfType<ModuleOp>();
        auto entries = parentModule ? parentModule->getAttrOfType<ArrayAttr>(attrName) : ArrayAttr();
        if (!entries)
        {
            return fields;
        }

        for (auto entry : entries.getAsRange<ArrayAttr>())
        {
            if (cast<TypeAttr>(entry[0]).getValue() == recordType)
            {
                auto indices = cast<DenseI32ArrayAttr>(entry[1]).asArrayRef();
                fields.append(indices.begin(), indices.end());
            }
        }

        return fields;
    }

    // The field of a class that holds the next object of a chain: of the class's own type, or of it or null, laid out as
    // the class's reference is. -1 if none, or if the class has subclasses (released through their vtables).
    int32_t chainFieldOf(mlir_ts::ClassType classType)
    {
        if (!subclassesOf(classType).empty())
        {
            return -1;
        }

        TypeConverterHelper tch(typeConverter);
        auto llvmClassType = tch.convertType(classType);
        auto storageType = classType.getStorageType();
        auto borrowing = borrowingFieldsOf(storageType);
        auto yielded = fieldsOf(OWN_YIELDED_FIELDS_ATTR_NAME, storageType);
        for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(storageType)))
        {
            if (llvm::is_contained(borrowing, static_cast<int32_t>(index)) || llvm::is_contained(yielded, static_cast<int32_t>(index)))
            {
                continue;
            }

            auto ofChain = fieldType == classType;
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(fieldType))
            {
                ofChain = llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                    return member == classType || isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member);
                });
            }

            if (ofChain && tch.convertType(fieldType) == llvmClassType)
            {
                return static_cast<int32_t>(index);
            }
        }

        return -1;
    }

    // `next` = the slot's object; while it is not null and this was its last reference: release its other fields, take
    // its chain field's object as the next, free it
    bool buildChainBody(mlir_ts::ClassType classType, mlir::Value slotPtr)
    {
        auto chainField = chainFieldOf(classType);
        if (chainField < 0)
        {
            return false;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        CodeLogicHelper clh(op, rewriter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto storageType = classType.getStorageType();
        auto llvmStorageType = tch.convertType(storageType);

        auto nextSlot = rewriter.create<LLVM::AllocaOp>(loc, ptrTy, ptrTy, clh.createI32ConstantOf(1));
        rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr), nextSlot);

        auto *entryBlock = rewriter.getInsertionBlock();
        auto *headerBlock = rewriter.splitBlock(entryBlock, rewriter.getInsertionPoint());
        rewriter.setInsertionPointToEnd(entryBlock);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, headerBlock);

        rewriter.setInsertionPointToStart(headerBlock);
        auto instanceValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, nextSlot);
        rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, ptrTy), nextSlot);
        emitIfLastReference(instanceValue, [&]() {
            releaseFields(storageType, instanceValue, false, {chainField});
            auto chainPtr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmStorageType, instanceValue,
                                                         ArrayRef<LLVM::GEPArg>{0, chainField});
            rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::LoadOp>(loc, ptrTy, chainPtr), nextSlot);
            // under own, an object WeakRefs still refer to stays as a tombstone (spec 84)
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                emitFreeOrBury(instanceValue);
            }
            else
            {
                emitFreeBlock(instanceValue);
            }
        });

        auto *continuationBlock = rewriter.getInsertionBlock();
        auto *exitBlock = rewriter.splitBlock(continuationBlock, rewriter.getInsertionPoint());
        rewriter.setInsertionPointToEnd(continuationBlock);
        auto next = rewriter.create<LLVM::LoadOp>(loc, ptrTy, nextSlot);
        auto hasNext = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, next, rewriter.create<LLVM::ZeroOp>(loc, ptrTy));
        rewriter.create<LLVM::CondBrOp>(loc, hasNext, headerBlock, exitBlock);
        rewriter.setInsertionPointToStart(exitBlock);
        return true;
    }

    void buildBody(mlir::Type typeIn, mlir::Value slotPtr)
    {
        // a @value value is its storage tuple: released field by field below
        auto type = MLIRTypeHelper::stripValueType(typeIn);

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        // a string is its own block
        if (isa<mlir_ts::StringType>(type))
        {
            auto strValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfLastReference(strValue, [&]() { emitFreeBlock(strValue); });
            return;
        }

        // an array value is a pointer to its header { data, length, capacity }; the header owns
        // the data block and, through it, the elements
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            buildArrayBody(arrayType, slotPtr);
            return;
        }

        // a class with a field of its own type (a linked list's `next`): a loop down the chain, not a call for each
        // object - 20,000 nodes overflowed the stack under own (#1844)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            if (buildChainBody(classType, slotPtr))
            {
                return;
            }
        }

        // a class or object reference owns the instance block
        if ((isa<mlir_ts::ClassType>(type) || isa<mlir_ts::ObjectType>(type)) && !isBoxedObject(type))
        {
            auto storageType = isa<mlir_ts::ClassType>(type) ? cast<mlir_ts::ClassType>(type).getStorageType()
                                                             : cast<mlir_ts::ObjectType>(type).getStorageType();

            auto instanceValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfLastReference(instanceValue, [&]() {
                if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
                {
                    releaseClassFields(classType, instanceValue);
                }
                else
                {
                    releaseFields(storageType, instanceValue, false, {}, {}, /*ofObject=*/true);
                    emitRestOfObject(storageType, instanceValue, REST_RELEASE);
                }
                // under own, an object WeakRefs still refer to stays as a tombstone (spec 84)
                if (compileOptions.memoryModel == MemoryModelOwn && isa<mlir_ts::ClassType>(type))
                {
                    emitFreeOrBury(instanceValue);
                }
                else
                {
                    emitFreeBlock(instanceValue);
                }
            });
            return;
        }

        // a WeakRef (own spec 84) is its target's pointer; it owns one weak count of the target, and
        // the last one to a tombstone frees the block
        if (isa<mlir_ts::WeakRefType>(type))
        {
            auto target = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfNonNull(target, [&]() { emitWeakDecRef(target); });
            return;
        }

        // a handle (own spec 23.2) is counted in every model that tracks ownership: the last one
        // releases the payload and frees the block
        if (auto sharedType = dyn_cast<mlir_ts::SharedType>(type))
        {
            auto handle = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfLastReference(handle, [&]() {
                releaseSlot(sharedType.getElementType(), handle);
                emitFreeBlock(handle);
            }, /*counted=*/true);
            return;
        }

        // a GpuArray's handle (gpuArray, under -mm=rc: the GPU runtime's counted block): the last reference gives the
        // array's GPU memory back, and the handle, through the runtime (GpuRuntime.c's __tslang_gpu_array_release); an
        // NpuArray's the same (NpuRuntime.c's __tslang_npu_array_release). On wasm no such array is made, and there is no
        // runtime to call.
        if (isa<mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type))
        {
            if (compileOptions.isWasm)
            {
                return;
            }

            auto handle = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfLastReference(handle, [&]() {
                LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
                auto releaseFunc = ch.getOrInsertFunction(
                    isa<mlir_ts::NpuArrayType>(type) ? "__tslang_npu_array_release" : "__tslang_gpu_array_release",
                    th.getFunctionType(th.getVoidType(), {ptrTy}));
                rewriter.create<LLVM::CallOp>(loc, releaseFunc, ValueRange{handle});
            }, /*counted=*/true);
            return;
        }

        // an "any" box owns its own block, and its payload's type is only known through the
        // tag (`unknown` is the same box, and under -mm=rc an `object` too)
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) || isBoxedObject(type))
        {
            auto boxValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfLastReference(boxValue, [&]() {
                auto anyStructType = LLVM::LLVMStructType::getLiteral(
                    rewriter.getContext(), {tch.convertType(th.getIndexType()), ptrTy, th.getI8Type()}, false);

                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, anyStructType, boxValue,
                                                            ArrayRef<LLVM::GEPArg>{0, ANY_TYPE});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                auto dataSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, anyStructType, boxValue,
                                                             ArrayRef<LLVM::GEPArg>{0, ANY_DATA});

                releaseViaDescriptor(tagValue, dataSlot, /*isInBox=*/true);
                emitFreeBlock(boxValue);
            });
            return;
        }

        // an interface is { vtable, this, type }: the reference it holds is `this`, and what
        // that points at is only known through the tag beside it. There is no block of the
        // interface's own to free - the value is a pair of pointers held wherever it sits.
        if (isa<mlir_ts::InterfaceType>(type))
        {
            releaseViaInterfaceTag(type, slotPtr, /*retaining=*/false);
            return;
        }

        // a closure is { func, this, type } and owns its `this` when that `this` is a capture
        // box - which is what the tag says, and says nothing where it is a bound method
        if (isa<mlir_ts::BoundFunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type))
        {
            releaseViaTagBesideThis(type, slotPtr, CLOSURE_TYPE_INDEX, /*retaining=*/false);
            return;
        }

        // a tagged union carries its payload inline, so there is no block of its own to
        // free - only the payload to release, again through the tag
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
            mlir::Type baseType;
            if (forDiscriminatedMember(loc, unionType, slotPtr, [&](mlir::Type member) { releaseSlot(member, slotPtr); }))
            {
            }
            else if (mth.isUnionTypeNeedsTag(loc, unionType, baseType))
            {
                auto llvmUnionType = tch.convertType(unionType);
                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                            ArrayRef<LLVM::GEPArg>{0, UNION_TAG_INDEX});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                              ArrayRef<LLVM::GEPArg>{0, UNION_VALUE_INDEX});

                // A null tag is a union that holds nothing yet, and that is the ordinary case
                // rather than a corner: a class instance comes out of calloc zeroed, and the
                // first assignment to a union field releases the old value before storing the
                // new one. The check has to be here, because getRecordPtrFromTag walks
                // backwards from the tag to find the descriptor - it would read through the
                // null long before the null check inside releaseViaDescriptor.
                emitIfNonNull(tagValue, [&]() { releaseViaDescriptor(tagValue, valueSlot); });
            }
            else
            {
                releaseSlot(baseType, slotPtr);
            }

            return;
        }

        // an optional carries its value inline behind a flag
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            buildOptionalBody(optionalType, slotPtr);
            return;
        }

        // everything left is record-shaped and inline: release what the fields own, free
        // nothing, because this value's storage belongs to whoever holds it
        releaseFields(type, slotPtr);
    }

    // Calls the retain routine of `type` on `slotPtr`, if it has one.
    void retainSlot(mlir::Type type, mlir::Value slotPtr)
    {
        auto routineName = getOrCreateRetainRoutine(type);
        if (routineName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{},
                                      FlatSymbolRefAttr::get(rewriter.getContext(), routineName), ValueRange{slotPtr});
    }

    // Retains each field an inline record-shaped value owns. `basePtr` addresses the record.
    void retainFields(mlir::Type recordType, mlir::Value basePtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto llvmRecordType = tch.convertType(recordType);

        for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(recordType)))
        {
            auto routineName = getOrCreateRetainRoutine(fieldType);
            if (routineName.empty())
            {
                continue;
            }

            auto fieldPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmRecordType, basePtr,
                                                         ArrayRef<LLVM::GEPArg>{0, (int32_t)index});
            rewriter.create<LLVM::CallOp>(loc, TypeRange{},
                                          FlatSymbolRefAttr::get(rewriter.getContext(), routineName),
                                          ValueRange{fieldPtr});
        }
    }

    // The retain counterpart of releaseViaDescriptor, reading the descriptor's retain slot.
    void retainViaDescriptor(mlir::Value tagValue, mlir::Value valueSlotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        TypeDescriptorLogic tdl(rewriter, tch, op->getLoc(), compileOptions);

        auto loc = op->getLoc();

        auto recordPtr = tdl.getRecordPtrFromTag(tagValue);
        auto retainPtrSlot =
            rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(),
                                         TypeDescriptorLogic::getRecordType(rewriter),
                                         recordPtr, ArrayRef<LLVM::GEPArg>{0, TYPE_DESCR_RETAIN});
        auto retainFn = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), retainPtrSlot);

        emitIfNonNull(retainFn, [&]() {
            mlir::SmallVector<mlir::Value> ops{retainFn, valueSlotPtr};
            auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{}, ops);
            callOp.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
            callOp.setOpBundleSizes({});
        });
    }

    // The mirror of buildBody, and it is shorter for one reason worth stating plainly:
    // retaining a *reference* stops at the block. Release recurses into an object's fields,
    // but only inside emitIfLastReference - that is, only when the block is about to die and
    // its fields' references die with it. A second reference to the same object does not
    // duplicate the object's own references to its fields, so retain must not touch them.
    // Only values held *inline* - tuples, optionals, tagged unions - propagate a retain
    // inwards, because copying one really does duplicate every reference it holds.
    void buildRetainBody(mlir::Type typeIn, mlir::Value slotPtr)
    {
        // a @value value is its storage tuple: retained field by field below
        auto type = MLIRTypeHelper::stripValueType(typeIn);

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        // each of these is a reference to a block of its own: string, class and object
        // instances, a Shared<T> handle, and an "any" box
        if (isa<mlir_ts::StringType>(type) || isa<mlir_ts::ClassType>(type) || isa<mlir_ts::SharedType>(type) ||
            isa<mlir_ts::ObjectType>(type) || isa<mlir_ts::AnyType>(type) || isa<mlir_ts::UnknownType>(type) ||
            isa<mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type))
        {
            // a retain --own-fallback=count kept adds an extra owner (but to a handle's rc count)
            if (countedRetains && !isa<mlir_ts::SharedType>(type))
            {
                emitExtraIncRef(rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr));
                return;
            }

            emitIncRef(rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr));
            return;
        }

        // a WeakRef copied (own spec 84): one more weak count of its target
        if (isa<mlir_ts::WeakRefType>(type))
        {
            auto target = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitIfNonNull(target, [&]() { emitWeakIncRef(target); });
            return;
        }

        // an array value is a pointer to its header { data, length, capacity }, and the header
        // is the counted block: the copy shares it, and it already holds whatever the elements
        // own. A null header (an empty array, R1) is skipped by emitIncRef
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            ArrayLayout layout(op, rewriter, typeConverter, compileOptions);
            auto header = layout.headerForRead(arrayType, slotPtr);
            if (countedRetains)
            {
                emitExtraIncRef(header);
                return;
            }

            emitIncRef(header);
            return;
        }

        // an interface holds one reference, to its `this`; copying the pair duplicates that
        // reference and nothing else, so this stops at the block like the cases above
        if (isa<mlir_ts::InterfaceType>(type))
        {
            // counted under own: `this` is a class or object instance's block - its descriptor has no
            // retain routine under own to go through (TypeOfOpLowering)
            if (countedRetains)
            {
                retainInterfaceThisExtraOwner(type, slotPtr);
                return;
            }

            releaseViaInterfaceTag(type, slotPtr, /*retaining=*/true);
            return;
        }

        // copying a closure duplicates its one reference to the capture box and nothing else
        if (isa<mlir_ts::BoundFunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type))
        {
            // counted under own: the box's descriptor has no retain routine under own (TypeOfOpLowering)
            if (countedRetains)
            {
                retainClosureBoxExtraOwner(type, slotPtr);
                return;
            }

            releaseViaTagBesideThis(type, slotPtr, CLOSURE_TYPE_INDEX, /*retaining=*/true);
            return;
        }

        // a tagged union carries its payload inline, so what it holds is copied with it
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
            mlir::Type baseType;
            if (forDiscriminatedMember(loc, unionType, slotPtr, [&](mlir::Type member) { retainSlot(member, slotPtr); }))
            {
            }
            else if (mth.isUnionTypeNeedsTag(loc, unionType, baseType))
            {
                auto llvmUnionType = tch.convertType(unionType);
                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                            ArrayRef<LLVM::GEPArg>{0, UNION_TAG_INDEX});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                              ArrayRef<LLVM::GEPArg>{0, UNION_VALUE_INDEX});

                // see the release side: a zeroed union holds nothing, and the tag has to be
                // checked here rather than inside retainViaDescriptor, which reads through it
                emitIfNonNull(tagValue, [&]() { retainViaDescriptor(tagValue, valueSlot); });
            }
            else
            {
                retainSlot(baseType, slotPtr);
            }

            return;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            buildRetainOptionalBody(optionalType, slotPtr);
            return;
        }

        // everything left is record-shaped and inline
        retainFields(type, slotPtr);
    }

    // An interface value's `this` gets an extra owner (a retain --own-fallback=count kept), unless the
    // interface is empty (a null vtable). Unlike rc (interfaceThisIsPlainBlock) this does not ask the
    // descriptor whether `this` is a block counted the plain way: under own descriptors have no retain
    // routine to compare with. It need not. An interface value is made only by ts.NewInterface, whose
    // `this` is a class instance, an object block (an object literal, a tuple or `any` boxed into one:
    // MLIRGenCast's castTupleToInterface and the "cloned object" path), or null (the null vtable, or a
    // null `this`, which emitExtraIncRef skips): each a block with an own header word. MLIRGen refuses
    // the rest: a @value class, a @cpp class, an array, a string, a function. (A Shared<T> handle cast
    // to an interface is no ts.NewInterface: it lowers to an invalid cast and reads garbage under
    // every model - a miscompile of its own, not a `this` this reaches.)
    void retainInterfaceThisExtraOwner(mlir::Type type, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmType = tch.convertType(type);

        auto vtableSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                       ArrayRef<LLVM::GEPArg>{0, DATA_VALUE_INDEX});
        auto vtableValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, vtableSlot);
        emitIfNonNull(vtableValue, [&]() {
            auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});
            emitExtraIncRef(rewriter.create<LLVM::LoadOp>(loc, ptrTy, thisSlot));
        });
    }

    // A closure is { func, this, type }: with a type beside it, `this` is its capture box, which it owns - one extra
    // owner of that block, which the box's release takes away before it frees it (emitIfLastReference). Without one,
    // `this` is a bound method's object, which the closure does not own: nothing to count.
    void retainClosureBoxExtraOwner(mlir::Type type, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmType = tch.convertType(type);

        auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                    ArrayRef<LLVM::GEPArg>{0, CLOSURE_TYPE_INDEX});
        auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
        emitIfNonNull(tagValue, [&]() {
            auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});
            emitExtraIncRef(rewriter.create<LLVM::LoadOp>(loc, ptrTy, thisSlot));
        });
    }

    void buildRetainOptionalBody(mlir_ts::OptionalType optionalType, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmOptionalType = tch.convertType(optionalType);

        auto hasValueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, OPTIONAL_HASVALUE_INDEX});
        auto hasValue = rewriter.create<LLVM::LoadOp>(loc, th.getLLVMBoolType(), hasValueSlot);

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                      ArrayRef<LLVM::GEPArg>{0, OPTIONAL_VALUE_INDEX});
        retainSlot(optionalType.getElementType(), valueSlot);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, hasValue, thenBlock, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    void buildOptionalBody(mlir_ts::OptionalType optionalType, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmOptionalType = tch.convertType(optionalType);

        auto hasValueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, OPTIONAL_HASVALUE_INDEX});
        auto hasValue = rewriter.create<LLVM::LoadOp>(loc, th.getLLVMBoolType(), hasValueSlot);

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto *thenBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(thenBlock);
        auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                      ArrayRef<LLVM::GEPArg>{0, OPTIONAL_VALUE_INDEX});
        releaseSlot(optionalType.getElementType(), valueSlot);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<LLVM::CondBrOp>(loc, hasValue, thenBlock, continuationBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    void buildArrayBody(mlir_ts::ArrayType arrayType, mlir::Value slotPtr)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        // the header { data, length, capacity } is the counted block (spec section 4). On its last
        // reference the header lets go of its data block, and frees itself. Under rc the data
        // block keeps a count of its own, as it did before the switch, and the header holds one
        // reference to it (ArrayLayout::make): a string made over it
        // (`<string><Opaque>Ref(buffer[0])`, the default library's convertNumber) holds another
        // and keeps it alive. On the data block's last reference: release the elements
        // [0, length) and free it. Under own the header is the data block's only owner, so the
        // block goes with it, as before. A null header (an empty array, R1) holds nothing and is
        // skipped by emitIfLastReference; a static header (a constant array in global data) is
        // immortal and never freed; a null data block is passed on to free(NULL)
        ArrayLayout layout(op, rewriter, typeConverter, compileOptions);
        auto header = layout.headerForRead(arrayType, slotPtr);

        emitIfLastReference(header, [&]() {
            auto dataSlot = layout.dataAddress(arrayType, header);
            auto dataValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, dataSlot);

            auto releaseData = [&]() {
                auto elementRoutine = getOrCreateReleaseRoutine(arrayType.getElementType());
                if (!elementRoutine.empty())
                {
                    auto sizeSlot = layout.lengthAddress(arrayType, header);
                    auto sizeValue = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, sizeSlot);

                    emitCountedLoop(sizeValue, [&](mlir::Value index) {
                        auto llvmElementType = tch.convertType(arrayType.getElementType());
                        auto elementPtr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmElementType, dataValue,
                                                                       ValueRange{index});
                        rewriter.create<LLVM::CallOp>(loc, TypeRange{},
                                                      FlatSymbolRefAttr::get(rewriter.getContext(), elementRoutine),
                                                      ValueRange{elementPtr});
                    });
                }

                emitFreeBlock(dataValue);
            };

            if (compileOptions.isRefCounted())
            {
                emitIfLastReference(dataValue, releaseData);
            }
            else
            {
                releaseData();
            }

            emitFreeBlock(header);
        });
    }

    // for (index = 0; index < count; index++) body(index)
    void emitCountedLoop(mlir::Value count, llvm::function_ref<void(mlir::Value)> body)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());

        auto *conditionBlock = rewriter.createBlock(continuationBlock, {llvmIndexType}, {loc});
        auto *bodyBlock = rewriter.createBlock(continuationBlock);

        rewriter.setInsertionPointToEnd(currentBlock);
        auto zero = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 0));
        rewriter.create<LLVM::BrOp>(loc, ValueRange{zero}, conditionBlock);

        rewriter.setInsertionPointToEnd(conditionBlock);
        auto index = conditionBlock->getArgument(0);
        auto keepGoing = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, index, count);
        rewriter.create<LLVM::CondBrOp>(loc, keepGoing, bodyBlock, continuationBlock);

        rewriter.setInsertionPointToEnd(bodyBlock);
        body(index);
        auto one = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1));
        auto nextIndex = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, index, one);
        rewriter.create<LLVM::BrOp>(loc, ValueRange{nextIndex}, conditionBlock);

        rewriter.setInsertionPointToStart(continuationBlock);
    }

    // Sets the shared bit of one block and then runs `thenBody` - the walk into what the block
    // holds - only when this call is what set it: not for null, not for an immortal block, not for
    // one already shared. The bit is the word's top bit, which an immortal word has too, so a word
    // that is not negative is exactly a block to mark. An atomic `or`: the count is left as it is.
    void emitMarkBlockShared(mlir::Value payloadPtr, llvm::function_ref<void()> thenBody)
    {
        emitIfNonNull(payloadPtr, [&]() {
            TypeHelper th(rewriter);
            TypeConverterHelper tch(typeConverter);
            LLVMCodeHelperBase ch(op, rewriter, typeConverter, compileOptions);
            auto loc = op->getLoc();

            auto wordType = th.getI32Type();
            auto blockPtr = ch.getCountPtr(loc, payloadPtr);
            auto word = emitCountLoad(loc, wordType, blockPtr);
            auto zero = rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, 0));
            auto isUnmarked = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, word, zero);

            auto *currentBlock = rewriter.getInsertionBlock();
            auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
            auto *markBlock = rewriter.createBlock(continuationBlock);

            rewriter.setInsertionPointToEnd(markBlock);
            rewriter.create<LLVM::AtomicRMWOp>(loc, LLVM::AtomicBinOp::_or, blockPtr,
                                               emitSharedBitConstant(loc, wordType),
                                               LLVM::AtomicOrdering::monotonic);
            thenBody();
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

            rewriter.setInsertionPointToEnd(currentBlock);
            rewriter.create<LLVM::CondBrOp>(loc, isUnmarked, markBlock, continuationBlock);
            rewriter.setInsertionPointToStart(continuationBlock);
        });
    }

    // Calls the share routine of `type` on `slotPtr`, if it has one.
    void shareSlot(mlir::Type type, mlir::Value slotPtr)
    {
        auto routineName = getOrCreateShareRoutine(type);
        if (routineName.empty())
        {
            return;
        }

        rewriter.create<LLVM::CallOp>(op->getLoc(), TypeRange{},
                                      FlatSymbolRefAttr::get(rewriter.getContext(), routineName), ValueRange{slotPtr});
    }

    // Calls the routine a descriptor holds in `descriptorSlot` (TYPE_DESCR_*) on `valueSlotPtr`, if
    // it holds one. `tagValue` must not be null.
    void callViaDescriptor(mlir::Value tagValue, mlir::Value valueSlotPtr, int32_t descriptorSlot)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        TypeDescriptorLogic tdl(rewriter, tch, op->getLoc(), compileOptions);

        auto loc = op->getLoc();

        auto recordPtr = tdl.getRecordPtrFromTag(tagValue);
        auto routinePtrSlot =
            rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(),
                                         TypeDescriptorLogic::getRecordType(rewriter),
                                         recordPtr, ArrayRef<LLVM::GEPArg>{0, descriptorSlot});
        auto routine = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), routinePtrSlot);

        emitIfNonNull(routine, [&]() {
            mlir::SmallVector<mlir::Value> ops{routine, valueSlotPtr};
            auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{}, ops);
            callOp.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
            callOp.setOpBundleSizes({});
        });
    }

    // The fields of a record-shaped value, `basePtr` addressing the record. Every field the release
    // routine would visit, and the ones it leaves to an owner elsewhere too: marking more than
    // another thread can reach costs atomic counts, marking less costs a race.
    void shareFields(mlir::Type recordType, mlir::Value basePtr, mlir::Value from = {})
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto llvmRecordType = tch.convertType(recordType);

        for (auto [index, fieldType] : llvm::enumerate(getFieldTypes(recordType)))
        {
            auto routineName = std::string();
            if (auto refFieldType = dyn_cast<mlir_ts::RefType>(fieldType))
            {
                // a `ref` to a tuple is a capture box (releaseFields); any other `ref` owns nothing
                if (isa<mlir_ts::TupleType>(refFieldType.getElementType()))
                {
                    routineName = getOrCreateCaptureBoxShareRoutine(refFieldType);
                }
            }
            else
            {
                routineName = getOrCreateShareRoutine(fieldType);
            }

            if (routineName.empty())
            {
                continue;
            }

            emitIfFieldFrom(recordType, static_cast<int32_t>(index), from, [&]() {
                auto fieldPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmRecordType, basePtr,
                                                             ArrayRef<LLVM::GEPArg>{0, (int32_t)index});
                rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), routineName),
                                              ValueRange{fieldPtr});
            });
        }
    }

    // The share routine's body, case for case with buildBody's.
    void buildShareBody(mlir::Type typeIn, mlir::Value slotPtr)
    {
        auto type = MLIRTypeHelper::stripValueType(typeIn);

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto ptrTy = th.getPtrType();

        if (isa<mlir_ts::StringType>(type))
        {
            auto strValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitMarkBlockShared(strValue, [&]() {});
            return;
        }

        // the header, then its data block, then the elements [0, length) - each only when the one
        // before it was not shared already. Under own the data block is not counted (its header is
        // its one owner, and frees it with itself), so it is not marked: the header's mark is what
        // stops a second walk
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            ArrayLayout layout(op, rewriter, typeConverter, compileOptions);
            auto header = layout.headerForRead(arrayType, slotPtr);
            emitMarkBlockShared(header, [&]() {
                auto dataValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, layout.dataAddress(arrayType, header));
                auto shareElements = [&]() {
                    auto elementRoutine = getOrCreateShareRoutine(arrayType.getElementType());
                    if (elementRoutine.empty())
                    {
                        return;
                    }

                    auto llvmIndexType = tch.convertType(th.getIndexType());
                    auto sizeValue = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, layout.lengthAddress(arrayType, header));
                    emitCountedLoop(sizeValue, [&](mlir::Value index) {
                        auto llvmElementType = tch.convertType(arrayType.getElementType());
                        auto elementPtr =
                            rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmElementType, dataValue, ValueRange{index});
                        rewriter.create<LLVM::CallOp>(loc, TypeRange{},
                                                      FlatSymbolRefAttr::get(rewriter.getContext(), elementRoutine),
                                                      ValueRange{elementPtr});
                    });
                };

                if (compileOptions.isRefCounted())
                {
                    emitMarkBlockShared(dataValue, shareElements);
                }
                else
                {
                    shareElements();
                }
            });
            return;
        }

        if ((isa<mlir_ts::ClassType>(type) || isa<mlir_ts::ObjectType>(type)) && !isBoxedObject(type))
        {
            auto storageType = isa<mlir_ts::ClassType>(type) ? cast<mlir_ts::ClassType>(type).getStorageType()
                                                             : cast<mlir_ts::ObjectType>(type).getStorageType();

            auto instanceValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitMarkBlockShared(instanceValue, [&]() {
                shareFields(storageType, instanceValue);
                if (isa<mlir_ts::ObjectType>(type))
                {
                    emitRestOfObject(storageType, instanceValue, REST_SHARE);
                }
            });
            return;
        }

        if (auto sharedType = dyn_cast<mlir_ts::SharedType>(type))
        {
            auto handle = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitMarkBlockShared(handle, [&]() { shareSlot(sharedType.getElementType(), handle); });
            return;
        }

        // a GpuArray's or an NpuArray's handle holds nothing the program counts
        if (isa<mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type))
        {
            auto handle = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitMarkBlockShared(handle, [&]() {});
            return;
        }

        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) || isBoxedObject(type))
        {
            auto boxValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, slotPtr);
            emitMarkBlockShared(boxValue, [&]() {
                auto anyStructType = LLVM::LLVMStructType::getLiteral(
                    rewriter.getContext(), {tch.convertType(th.getIndexType()), ptrTy, th.getI8Type()}, false);

                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, anyStructType, boxValue,
                                                            ArrayRef<LLVM::GEPArg>{0, ANY_TYPE});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                auto dataSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, anyStructType, boxValue,
                                                             ArrayRef<LLVM::GEPArg>{0, ANY_DATA});
                emitIfNonNull(tagValue, [&]() { callViaDescriptor(tagValue, dataSlot, TYPE_DESCR_SHARE); });
            });
            return;
        }

        // { vtable, this }: the tag of what `this` points at is the vtable's first slot
        if (isa<mlir_ts::InterfaceType>(type))
        {
            auto llvmType = tch.convertType(type);
            auto vtableSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                           ArrayRef<LLVM::GEPArg>{0, DATA_VALUE_INDEX});
            auto vtableValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, vtableSlot);
            auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});
            emitIfNonNull(vtableValue, [&]() {
                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, ptrTy, vtableValue,
                                                            ArrayRef<LLVM::GEPArg>{INTERFACE_VTABLE_TYPE_SLOT});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                emitIfNonNull(tagValue, [&]() { callViaDescriptor(tagValue, thisSlot, TYPE_DESCR_SHARE); });
            });
            return;
        }

        // { func, this, type }: the tag beside `this` says what `this` is - a capture box, or the
        // object a method is bound to
        if (isa<mlir_ts::BoundFunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type))
        {
            auto llvmType = tch.convertType(type);
            auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                        ArrayRef<LLVM::GEPArg>{0, CLOSURE_TYPE_INDEX});
            auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
            auto thisSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmType, slotPtr,
                                                         ArrayRef<LLVM::GEPArg>{0, THIS_VALUE_INDEX});
            emitIfNonNull(tagValue, [&]() { callViaDescriptor(tagValue, thisSlot, TYPE_DESCR_SHARE); });
            return;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
            mlir::Type baseType;
            if (forDiscriminatedMember(loc, unionType, slotPtr, [&](mlir::Type member) { shareSlot(member, slotPtr); }))
            {
            }
            else if (mth.isUnionTypeNeedsTag(loc, unionType, baseType))
            {
                auto llvmUnionType = tch.convertType(unionType);
                auto tagSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                            ArrayRef<LLVM::GEPArg>{0, UNION_TAG_INDEX});
                auto tagValue = rewriter.create<LLVM::LoadOp>(loc, ptrTy, tagSlot);
                auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmUnionType, slotPtr,
                                                              ArrayRef<LLVM::GEPArg>{0, UNION_VALUE_INDEX});
                emitIfNonNull(tagValue, [&]() { callViaDescriptor(tagValue, valueSlot, TYPE_DESCR_SHARE); });
            }
            else
            {
                shareSlot(baseType, slotPtr);
            }

            return;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            auto llvmOptionalType = tch.convertType(optionalType);
            auto hasValueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                             ArrayRef<LLVM::GEPArg>{0, OPTIONAL_HASVALUE_INDEX});
            auto hasValue = rewriter.create<LLVM::LoadOp>(loc, th.getLLVMBoolType(), hasValueSlot);

            auto *currentBlock = rewriter.getInsertionBlock();
            auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
            auto *thenBlock = rewriter.createBlock(continuationBlock);

            rewriter.setInsertionPointToEnd(thenBlock);
            auto valueSlot = rewriter.create<LLVM::GEPOp>(loc, ptrTy, llvmOptionalType, slotPtr,
                                                          ArrayRef<LLVM::GEPArg>{0, OPTIONAL_VALUE_INDEX});
            shareSlot(optionalType.getElementType(), valueSlot);
            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock);

            rewriter.setInsertionPointToEnd(currentBlock);
            rewriter.create<LLVM::CondBrOp>(loc, hasValue, thenBlock, continuationBlock);
            rewriter.setInsertionPointToStart(continuationBlock);
            return;
        }

        // record-shaped and inline: the value's storage is its holder's, only its fields reach blocks
        shareFields(type, slotPtr);
    }
};

} // namespace typescript

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_OWNERSHIPROUTINELOGIC_H_
