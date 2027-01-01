#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPER_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPER_H_

#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "TypeScript/LowerToLLVM/TypeHelper.h"
#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/CodeLogicHelper.h"
#include "TypeScript/LowerToLLVM/CastLogicHelper.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelperBase.h"
#include "TypeScript/LowerToLLVM/ArrayLayout.h"
#include "TypeScript/LowerToLLVM/TypeDescriptorLogic.h"

#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/xxhash.h"

#define DEBUG_TYPE "llvm"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

class LLVMCodeHelper : public LLVMCodeHelperBase
{
  public:
    LLVMCodeHelper(Operation *op, PatternRewriter &rewriter, const TypeConverter *typeConverter, CompileOptions &compileOptions) 
        : LLVMCodeHelperBase(op, rewriter, typeConverter, compileOptions)
    {
    }

    // The name of the global that holds a constant: `prefix` and a hash of the constant's text - its
    // type and elements, as MLIR prints them. A global is shared by every constant with the same
    // name, so the name has to follow the content. hash_value of an attribute or a type hashes its
    // address: weakly mixed, two arrays' names were often only a few hundred apart and could meet,
    // handing one constant array another's data, and they changed from one run to the next.
    std::string calc_hash_value(ArrayAttr &arrayAttr, mlir::Type llvmType, const char *prefix) const
    {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << llvmType << '|' << arrayAttr;

        std::stringstream vecVarName;
        vecVarName << prefix << llvm::xxh3_64bits(text);

        return vecVarName.str();
    }

    std::string getStorageTupleName(std::string value)
    {
        auto opHash = std::hash<std::string>{}(value);

        std::stringstream strVarName;
        strVarName << "s_" << opHash;

        return strVarName.str();
    }

    LLVM::GlobalOp createUndefGlobalVarIfNew(StringRef name, mlir::Type type, mlir::Attribute value, bool isConst,
                                                  LLVM::Linkage linkage = LLVM::Linkage::Internal)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        // Create the global at the entry of the module.
        LLVM::GlobalOp global;
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            global = createGlobal(loc, type, isConst, linkage, name, value);

            {
                setStructWritingPoint(global);

                mlir::Value undefVal = rewriter.create<LLVM::UndefOp>(loc, type);
                rewriter.create<LLVM::ReturnOp>(loc, mlir::ValueRange{undefVal});
            }

            return global;
        }

        return global;
    }

    LLVM::GlobalOp createGlobalVarIfNew(StringRef name, mlir::Type type, mlir::Attribute value, bool isConst, mlir::Region &initRegion,
                                             LLVM::Linkage linkage = LLVM::Linkage::Internal, StringRef section = "")
    {
        LLVM::GlobalOp global;

        if (!type)
        {
            return global;
        }

        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        // Create the global at the entry of the module.
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            auto effectiveValue = value;
            if (effectiveValue && linkage == LLVM::Linkage::Appending && !isa<mlir::ArrayAttr>(effectiveValue))
            {
                effectiveValue = rewriter.getArrayAttr({effectiveValue});
            }

            global = createGlobal(loc, type, isConst, linkage, name, effectiveValue);
            if (section.size() > 0)
            {
                global.setSection(section);
            }

            if (!effectiveValue && !initRegion.empty())
            {
                setStructWritingPoint(global);

                rewriter.inlineRegionBefore(initRegion, &global.getInitializer().back());
                rewriter.eraseBlock(&global.getInitializer().back());
            }

            return global;
        } else if (linkage == LLVM::Linkage::Appending && global.getLinkageAttr().getLinkage() == linkage) {
            SmallVector<mlir::Attribute> values(cast<mlir::ArrayAttr>(global.getValueAttr()).getValue());
            values.push_back(value);
            
            auto newArrayAttr = rewriter.getArrayAttr(values);
            
            global.setValueAttr(newArrayAttr);

            auto arrayType = cast<LLVM::LLVMArrayType>(global.getGlobalType());
            global.setGlobalType(LLVM::LLVMArrayType::get(arrayType.getElementType(), arrayType.getNumElements() + 1));
        }

        return global;
    }

    LLVM::GlobalOp createGlobalVarRegionWithAppendingSymbolRef(StringRef name, FlatSymbolRefAttr nameValue, StringRef section = "")
    {
        LLVM::GlobalOp global;

        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);
        auto ptrType = th.getPtrType();

        // Create the global at the entry of the module.
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            TypeHelper th(rewriter);
            auto arrayPtrType = LLVM::LLVMArrayType::get(ptrType, 1);

            global = createGlobal(loc, arrayPtrType, false, LLVM::Linkage::Appending, name, mlir::Attribute{});
            if (section.size() > 0)
            {
                global.setSection(section);
            }

            setStructWritingPoint(global);

            auto arrayType = th.getArrayType(ptrType, 1);
            mlir::Value arrayVal = rewriter.create<LLVM::UndefOp>(loc, arrayType);

            auto addrValue = rewriter.create<LLVM::AddressOfOp>(loc, ptrType, nameValue);
            auto globalNameAddr = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, addrValue, ArrayRef<LLVM::GEPArg>{0});

            arrayVal = rewriter.create<LLVM::InsertValueOp>(loc, arrayVal, globalNameAddr, MLIRHelper::getStructIndex(rewriter, 0));

            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{arrayVal});

            return global;
        } else if (global.getLinkageAttr().getLinkage() == LLVM::Linkage::Appending) {
            auto arrayType = cast<LLVM::LLVMArrayType>(global.getGlobalType());

            auto newIndex = arrayType.getNumElements();
            auto newCount = newIndex + 1;
            auto newArrayType = LLVM::LLVMArrayType::get(arrayType.getElementType(), newCount);

            global.setGlobalType(newArrayType);

            global.getBodyRegion().walk(
                [&](mlir::Operation *op) {
                    if (auto undefOp = dyn_cast_or_null<LLVM::UndefOp>(op))
                    {
                        undefOp.getResult().setType(newArrayType);
                    }
                    else if (auto insertValueOp = dyn_cast_or_null<LLVM::InsertValueOp>(op))
                    {
                        insertValueOp.getResult().setType(newArrayType);
                    }
                });

            auto returnOp = global.getBodyRegion().back().getTerminator();
            rewriter.setInsertionPoint(returnOp);

            auto returnOpTyped = cast<LLVM::ReturnOp>(returnOp);
            auto arrayVal = returnOpTyped.getArg();

            auto addrValue = rewriter.create<LLVM::AddressOfOp>(loc, ptrType, nameValue);
            auto globalNameAddr = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, addrValue, ArrayRef<LLVM::GEPArg>{0});

            arrayVal = rewriter.create<LLVM::InsertValueOp>(loc, arrayVal, globalNameAddr, MLIRHelper::getStructIndex(rewriter, newIndex));

            returnOpTyped.getArgMutable().assign({arrayVal});
        }

        return global;
    }    

    mlir::func::FuncOp createFunctionFromRegion(mlir::Location location, StringRef name, mlir::Region &initRegion, StringRef saveToGlobalName)
    {
        TypeHelper th(rewriter);

        // TODO: finish it
        auto newFuncOp = LLVMGlobalsIndex::createSymbol<mlir::func::FuncOp>(
            compileOptions, rewriter, location, name,
            mlir::FunctionType::get(rewriter.getContext(), llvm::ArrayRef<mlir::Type>(), llvm::ArrayRef<mlir::Type>()));
        // the per-symbol "__cctor" is only ever called from this module's own global ctors / __mlir_gctors.
        // keep it internal so it is not exported - otherwise an executable and a shared lib that both
        // define e.g. "A.Origin__cctor" interpose each other (ELF gives the executable's copy priority),
        // and the shared lib's __mlir_gctors ends up calling the executable's cctor, leaving the shared
        // lib's globals uninitialized (null deref at runtime in -shared/-gctors-as-method builds).
        newFuncOp.setPrivate();
        newFuncOp->setAttr("llvm.linkage",
                           LLVM::LinkageAttr::get(rewriter.getContext(), LLVM::Linkage::Internal));
        if (!initRegion.empty())
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);

            mlir::Block *block = rewriter.createBlock(&newFuncOp.getBody());
            rewriter.setInsertionPoint(block, block->begin());

            rewriter.inlineRegionBefore(initRegion, &newFuncOp.getBody().back());

            // last inserted block
            auto lastBlock = newFuncOp.getBody().back().getPrevNode();

            LLVM_DEBUG(llvm::dbgs() << "\n!! new func last block: "; lastBlock->dump(); llvm::dbgs() << "\n";);

            LLVM_DEBUG(llvm::dbgs() << "\n!! new func terminator: " << *lastBlock->getTerminator() << "\n";);

            rewriter.setInsertionPoint(lastBlock->getTerminator());

            if (!saveToGlobalName.empty())
            {
                auto value = lastBlock->getTerminator()->getOperand(0);
                auto resultType = value.getType();

                LLVM_DEBUG(llvm::dbgs() << "\n!! value type: " << resultType << "\n";);

                auto addrToSave = rewriter.create<mlir_ts::AddressOfOp>(
                    location, mlir_ts::RefType::get(resultType), ::mlir::FlatSymbolRefAttr::get(rewriter.getContext(), saveToGlobalName),
                    ::mlir::IntegerAttr());
                rewriter.create<mlir_ts::StoreOp>(location, value, addrToSave);
            }

            // don't let replaceOpWithNewOp inherit the replaced terminator's own location - that
            // terminator (a GlobalResultOp from the global's original initializer) still carries
            // whatever "live" source location the initializer happened to be built with (which,
            // for a lazily-triggered global, can be deep inside an unrelated function's body -
            // see the caller in LowerToLLVM.cpp for the full explanation). Use this function's
            // own (already correct) `location` instead, matching newFuncOp's.
            rewriter.setInsertionPoint(lastBlock->getTerminator());
            rewriter.create<mlir::func::ReturnOp>(location, mlir::ValueRange{});
            rewriter.eraseOp(lastBlock->getTerminator());

            rewriter.eraseBlock(&newFuncOp.getBody().back());

            LLVM_DEBUG(llvm::dbgs() << "\n!! new func: " << newFuncOp << "\n";);
        }

        return newFuncOp;
    }

    mlir::LogicalResult createGlobalConstructorIfNew(StringRef name, mlir::Type type, LLVM::Linkage linkage,
                                                     std::function<void(LLVMCodeHelper *)> buildFunc)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        // Create the global at the entry of the module.
        LLVM::GlobalOp global = lookupGlobal(parentModule, name);
        if (!global)
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            global = createGlobal(loc, type, true, linkage, name, mlir::Attribute());

            {
                setStructWritingPoint(global);
                buildFunc(this);
            }

            return success();
        }

        return failure();
    }

    mlir::Value getAddressOfGlobalVar(StringRef name, mlir::Type type, int32_t index = 0)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        // Get the pointer to the first character in the global string.
        mlir::Value globalPtr = rewriter.create<LLVM::AddressOfOp>(loc, type, name);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), type, globalPtr, ArrayRef<LLVM::GEPArg>{index});
    }

    StringAttr getStringAttrWith0(std::string value)
    {
        return rewriter.getStringAttr(StringRef(value.data(), value.length() + 1));
    }

    // Emits, once per concrete type, the static descriptor for that type, and returns a
    // pointer to its trailing name bytes. That pointer is the runtime type tag: it reads as
    // an ordinary NUL-terminated type name, and the record is at `tag - sizeof(record)`.
    // See TYPE_DESCR_* in Defines.h.
    // `variant` keeps apart two records of one type whose routines differ (-mm=own's borrowing
    // capture box); it is not part of the name the record carries.
    mlir::Value getOrCreateTypeDescriptorName(mlir::Type type, std::string name, int kind,
                                             StringRef releaseRoutineName, StringRef retainRoutineName,
                                             StringRef shareRoutineName, StringRef variant = "", uint32_t layout = 0,
                                             StringRef callRoutineName = "", StringRef keysRoutineName = "")
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        // keyed by the concrete type rather than by the name: every class reports the name
        // "class", but each needs its own record, which is the point of having one at all
        std::stringstream varName;
        varName << "td_" << MLIRHelper::hashOfType(type) << variant.str() << "_" << name;

        TypeConverterHelper tch(typeConverter);
        auto recordType = TypeDescriptorLogic::getRecordType(rewriter);
        // (a tag is read as a string: after the name, its hash - StringHash.h)
        auto nameBytes = ts_stringhash::textWithHash(StringRef(name).take_until([](char c) { return c == '\0'; }));
        auto nameArrayType = th.getArrayType(th.getI8Type(), nameBytes.size());
        auto descriptorType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {recordType, nameArrayType}, false);

        LLVM::GlobalOp global;
        if (!(global = lookupGlobal(parentModule, varName.str())))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            global = createGlobal(loc, descriptorType, true, LLVM::Linkage::Internal, varName.str(),
                                                     mlir::Attribute{});

            setStructWritingPoint(global);

            auto i32Ty = th.getI32Type();

            mlir::Value recordValue = rewriter.create<LLVM::UndefOp>(loc, recordType);
            setStructValue(loc, recordValue, rewriter.create<LLVM::ConstantOp>(loc, i32Ty, rewriter.getI32IntegerAttr(kind)),
                           TYPE_DESCR_KIND);
            setStructValue(loc, recordValue,
                           rewriter.create<LLVM::ConstantOp>(loc, i32Ty, rewriter.getI32IntegerAttr((int32_t)layout)),
                           TYPE_DESCR_LAYOUT);
            // empty when the type owns no heap memory, which a null slot states positively:
            // "nothing to release", rather than leaving it unknown
            mlir::Value releaseValue =
                releaseRoutineName.empty()
                    ? (mlir::Value)rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType())
                    : (mlir::Value)rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), releaseRoutineName);
            setStructValue(loc, recordValue, releaseValue, TYPE_DESCR_RELEASE);
            mlir::Value retainValue =
                retainRoutineName.empty()
                    ? (mlir::Value)rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType())
                    : (mlir::Value)rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), retainRoutineName);
            setStructValue(loc, recordValue, retainValue, TYPE_DESCR_RETAIN);
            mlir::Value shareValue =
                shareRoutineName.empty()
                    ? (mlir::Value)rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType())
                    : (mlir::Value)rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), shareRoutineName);
            setStructValue(loc, recordValue, shareValue, TYPE_DESCR_SHARE);
            mlir::Value callValue =
                callRoutineName.empty()
                    ? (mlir::Value)rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType())
                    : (mlir::Value)rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), callRoutineName);
            setStructValue(loc, recordValue, callValue, TYPE_DESCR_CALL);
            mlir::Value keysValue =
                keysRoutineName.empty()
                    ? (mlir::Value)rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType())
                    : (mlir::Value)rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), keysRoutineName);
            setStructValue(loc, recordValue, keysValue, TYPE_DESCR_KEYS);
            setStructValue(loc, recordValue,
                           rewriter.create<LLVM::ConstantOp>(
                               loc, i32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(StringRef(name).take_until([](char c) { return c == '\0'; }).size()))),
                           TYPE_DESCR_TEXT_LENGTH);
            // a tag doubles as a string payload, so what precedes the name has to read as an
            // immortal block header - see TYPE_DESCR_BLOCK_HEADER
            setStructValue(loc, recordValue,
                           rewriter.create<LLVM::ConstantOp>(
                               loc, i32Ty, rewriter.getI32IntegerAttr(HEAP_BLOCK_IMMORTAL)),
                           TYPE_DESCR_BLOCK_HEADER);

            mlir::Value descriptorValue = rewriter.create<LLVM::UndefOp>(loc, descriptorType);
            setStructValue(loc, descriptorValue, recordValue, 0);
            setStructValue(loc, descriptorValue,
                           rewriter.create<LLVM::ConstantOp>(loc, nameArrayType, rewriter.getStringAttr(nameBytes)), 1);

            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{descriptorValue});

            // the header immediately before the name is read as a whole word
            global.setAlignment(getHeapBlockHeaderSize());
        }

        mlir::Value globalPtr = rewriter.create<LLVM::AddressOfOp>(loc, global);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), descriptorType, globalPtr, ArrayRef<LLVM::GEPArg>{0, 1, 0});
    }

    // a symbol: the address of what String(symbol) gives, and behind its end the name that tells it from another
    // (ConstantOpLowering)
    mlir::Value getOrCreateGlobalSymbol(StringRef name)
    {
        auto text = MLIRHelper::symbolText(name);
        text.push_back('\0');
        text.append(name.str());
        return getOrCreateGlobalString(text);
    }

    // the name of the global holding a constant array's data
    std::string getGlobalArrayName(mlir::Type originalElementType, unsigned size, ArrayAttr arrayAttr)
    {
        std::stringstream ss;
        // the size apart from the hash: "a_2" + "11..." and "a_21" + "1..." were the same name
        ss << "a_" << size << "_";
        return calc_hash_value(arrayAttr, originalElementType, ss.str().c_str());
    }

    mlir::Value getOrCreateGlobalArray(mlir::Type originalElementType, unsigned size, ArrayAttr arrayAttr)
    {
        auto vecVarName = getGlobalArrayName(originalElementType, size, arrayAttr);
        return getOrCreateGlobalArray(originalElementType, vecVarName, size, arrayAttr);
    }

    // a constant array as an array value: a static header over the static data, nothing
    // allocated, so it can sit inside another global's initializer (ArrayLayout::makeStatic)
    mlir::Value getReadOnlyRTArray(mlir::Location loc, mlir_ts::ArrayType originalArrayType, ArrayAttr arrayValue)
    {
        auto size = arrayValue.size();
        auto vecVarName = getGlobalArrayName(originalArrayType.getElementType(), size, arrayValue);
        // creates the data global; its address is taken again inside the header's initializer
        getOrCreateGlobalArray(originalArrayType.getElementType(), vecVarName, size, arrayValue);

        // getOrCreateGlobalArray puts an immortal block word in front of the data under rc and own
        auto dataOffsetBytes = compileOptions.tracksOwnership() ? getHeapBlockHeaderSize() : 0;
        return ArrayLayout(op, rewriter, typeConverter, compileOptions)
            .makeStatic(originalArrayType, vecVarName, dataOffsetBytes, size);
    }

    mlir::Value getArrayValue(mlir::Type originalElementType, mlir::Type llvmElementType, unsigned size,
                                       ArrayAttr arrayAttr)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);

        auto arrayType = th.getArrayType(llvmElementType, size);
        mlir::Value arrayVal = rewriter.create<LLVM::UndefOp>(loc, arrayType);

        // dense value
        auto value = arrayAttr.getValue();
        if (value.size() == 0/*|| dyn_cast<mlir_ts::AnyType>(originalElementType)*/)
        {
            for (auto item : arrayAttr.getValue())
            {
                // it must be '[]' empty array
                assert(false);
            }

            return arrayVal;
        }
        else if (llvmElementType.isIntOrFloat())
        {
            llvm_unreachable("it should be process in constant with denseattr value");
        }
        // (or `"a" | "b"`, of `["a", "b"] as const`: the texts)
        else if (isa<mlir_ts::StringType, mlir_ts::SymbolType>(originalElementType)
                 || (isa<mlir_ts::LiteralType, mlir_ts::UnionType>(originalElementType)
                     && llvm::all_of(value, llvm::IsaPred<StringAttr>)))
        {
            auto position = 0;
            for (auto item : arrayAttr.getValue())
            {
                auto strValue = mlir::cast<StringAttr>(item).getValue().str();
                auto itemVal = isa<mlir_ts::SymbolType>(originalElementType) ? getOrCreateGlobalSymbol(strValue)
                                                                             : getOrCreateGlobalString(strValue);

                arrayVal = rewriter.create<LLVM::InsertValueOp>(loc, arrayVal, itemVal, MLIRHelper::getStructIndex(rewriter, position++));
            }

            return arrayVal;
        }
        else if (auto originalArrayType = dyn_cast<mlir_ts::ArrayType>(originalElementType))
        {
            // TODO: implement ReadOnlyRTArray; as RTArray may contains ConstArray data (so using not editable memory)
            auto position = 0;
            for (auto item : arrayAttr.getValue())
            {
                auto arrayValue = mlir::cast<ArrayAttr>(item);
                auto itemVal = getReadOnlyRTArray(loc, originalArrayType, arrayValue);

                arrayVal = rewriter.create<LLVM::InsertValueOp>(loc, arrayVal, itemVal, MLIRHelper::getStructIndex(rewriter, position++));
            }

            return arrayVal;
        }
        else if (isa<mlir_ts::ConstArrayType>(originalElementType))
        {
            llvm_unreachable("ConstArrayType must not be used in array, use normal ArrayType (the same way as StringType)");
        }
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(originalElementType))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
            auto position = 0;
            for (auto item : arrayAttr.getValue())
            {
                auto tupleVal = getTupleFromArrayAttr(loc, cast<mlir_ts::ConstTupleType>(mth.convertTupleTypeToConstTupleType(tupleType)), mlir::cast<LLVM::LLVMStructType>(llvmElementType),
                                                        dyn_cast<ArrayAttr>(item));
                arrayVal = rewriter.create<LLVM::InsertValueOp>(loc, arrayVal, tupleVal, MLIRHelper::getStructIndex(rewriter, position++));
            }

            return arrayVal;
        }
        else if (isa<mlir_ts::ConstTupleType>(originalElementType))
        {
            llvm_unreachable("ConstTupleType must not be used in array, use normal TupleType (the same way as StringType)");
        }            

        // every element type a const-folded array literal (ArrayAttr) can actually carry at this
        // lowering stage is handled above (int/float go through the dense-attr path); tried a
        // few plausible triggers (null elements, a mixed number|string union) and neither reached
        // here - documented in docs/not-implemented-audit.md as likely dead rather than confirmed.
        LLVM_DEBUG(llvm::dbgs() << "type: "; originalElementType.dump(); llvm::dbgs() << "\n";);
        op->emitError() << TSLANG_CODE(20009) << "array literal is not supported for this element type";
        return mlir::Value();
    }

    mlir::Value getOrCreateGlobalArray(mlir::Type originalElementType, StringRef name, unsigned size,
                                       ArrayAttr arrayAttr)
    {
        // `["hello" as const]`: elements of a literal type are its base type's values
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(originalElementType))
        {
            originalElementType = literalType.getElementType();
        }

        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);
        auto llvmIndexType = typeConverter->convertType(th.getIndexType());
        auto llvmElementType = typeConverter->convertType(originalElementType);

        auto ptrType = th.getPtrType();
        auto arrayType = th.getArrayType(llvmElementType, size);

        // A constant array is a block like any other under reference counting: an element of it
        // can be bound to a local that takes a reference, so the same header word has to sit in
        // front of the data, marked immortal - exactly as it does for a string literal. Without
        // it a retain reads, and a release writes, the word before a read-only global.
        auto withHeader = compileOptions.tracksOwnership();
        auto headerSize = getHeapBlockHeaderSize();

        // Create the global at the entry of the module.
        LLVM::GlobalOp global;
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            // dense value
            auto value = arrayAttr.getValue();
            auto isDense = value.size() > 0 && llvmElementType.isIntOrIndexOrFloat();

            mlir::Type dataType = arrayType;
            DenseElementsAttr denseAttr;
            if (isDense)
            {
                // A vector of elements narrower than a byte (a boolean's i1) is packed into bits, but
                // array elements are read one byte apart: `[false, true]` read back as garbage. Such
                // data is an array, laid out a byte per element, like the elements it is copied to.
                auto shapeSize = static_cast<int64_t>(value.size());
                auto packedIntoBits = llvmElementType.isInteger() && llvmElementType.getIntOrFloatBitWidth() % 8 != 0;
                mlir::ShapedType shapedType = packedIntoBits
                    ? (mlir::ShapedType)mlir::RankedTensorType::get({shapeSize}, llvmElementType)
                    : (mlir::ShapedType)mlir::VectorType::get({shapeSize}, llvmElementType);
                dataType = packedIntoBits ? arrayType : (mlir::Type)shapedType;

                if (llvmElementType.isIntOrIndex())
                {
                    SmallVector<APInt> values;
                    std::for_each(std::begin(value), std::end(value), [&] (auto &value_) {
                        values.push_back(cast<mlir::IntegerAttr>(value_).getValue());
                    });

                    denseAttr = DenseElementsAttr::get(shapedType, values);
                }
                else
                {
                    SmallVector<APFloat> values;
                    std::for_each(std::begin(value), std::end(value), [&] (auto &value_) {
                        values.push_back(cast<mlir::FloatAttr>(value_).getValue());
                    });

                    denseAttr = DenseElementsAttr::get(shapedType, values);
                }
            }

            if (withHeader)
            {
                seekLast(parentModule.getBody());

                OpBuilder::InsertionGuard guard(rewriter);

                // packed, because the header has to sit exactly one word in front of the data:
                // an unpacked struct pads to the data's own alignment, and a vector of three
                // i32 wants sixteen bytes, which would put the header two words back instead
                auto blockType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {getHeapBlockWordType(), dataType},
                                                                  /*isPacked=*/true);
                global = createGlobal(loc, blockType, true, LLVM::Linkage::Internal, name, mlir::Attribute{});

                setStructWritingPoint(global);

                mlir::Value blockVal = rewriter.create<LLVM::UndefOp>(loc, blockType);
                blockVal = rewriter.create<LLVM::InsertValueOp>(
                    loc, blockVal,
                    rewriter.create<LLVM::ConstantOp>(loc, getHeapBlockWordType(),
                                                      rewriter.getIntegerAttr(getHeapBlockWordType(), HEAP_BLOCK_IMMORTAL)),
                    MLIRHelper::getStructIndex(rewriter, 0));

                mlir::Value dataVal = isDense
                                          ? (mlir::Value)rewriter.create<LLVM::ConstantOp>(loc, dataType, denseAttr)
                                          : getArrayValue(originalElementType, llvmElementType, size, arrayAttr);
                blockVal = rewriter.create<LLVM::InsertValueOp>(loc, blockVal, dataVal, MLIRHelper::getStructIndex(rewriter, 1));

                rewriter.create<LLVM::ReturnOp>(loc, ValueRange{blockVal});

                // the header is read as a whole word, so the block base has to be word-aligned
                global.setAlignment(headerSize);
            }
            else if (isDense)
            {
                seekLast<DenseElementsAttr>(parentModule.getBody());

                global = createGlobal(loc, /*arrayType*/dataType, true, LLVM::Linkage::Internal, name, denseAttr);
            }
            else
            {
                seekLast(parentModule.getBody());

                OpBuilder::InsertionGuard guard(rewriter);

                global = createGlobal(loc, arrayType, true, LLVM::Linkage::Internal, name, mlir::Attribute{});

                setStructWritingPoint(global);

                mlir::Value arrayVal = getArrayValue(originalElementType, llvmElementType, size, arrayAttr);

                rewriter.create<LLVM::ReturnOp>(loc, ValueRange{arrayVal});
            }
        }

        // Get the pointer to the first element - past the header, when there is one.
        mlir::Value globalPtr = rewriter.create<LLVM::AddressOfOp>(loc, global);
        return withHeader ? rewriter.create<LLVM::GEPOp>(loc, ptrType, global.getType(), globalPtr, ArrayRef<LLVM::GEPArg>{0, 1})
                          : rewriter.create<LLVM::GEPOp>(loc, ptrType, global.getType(), globalPtr, ArrayRef<LLVM::GEPArg>{0, 0});
    }

    mlir::LogicalResult setStructWritingPoint(LLVM::GlobalOp globalOp)
    {
        Region &region = globalOp.getInitializerRegion();
        mlir::Block *block = rewriter.createBlock(&region);

        rewriter.setInsertionPoint(block, block->begin());

        return mlir::success();
    }

    mlir::LogicalResult setStructWritingPointToStart(LLVM::GlobalOp globalOp)
    {
        rewriter.setInsertionPointToStart(&globalOp.getInitializerRegion().front());
        return mlir::success();
    }

    mlir::LogicalResult setStructWritingPointToEnd(LLVM::GlobalOp globalOp)
    {
        rewriter.setInsertionPoint(globalOp.getInitializerRegion().back().getTerminator());
        return mlir::success();
    }

    mlir::LogicalResult setStructValue(mlir::Location loc, mlir::Value &structVal, mlir::Value itemValue, unsigned index)
    {
        structVal = rewriter.create<LLVM::InsertValueOp>(loc, structVal, itemValue, MLIRHelper::getStructIndex(rewriter, index));
        return mlir::success();
    }

    mlir::Value getStructFromArrayAttr(Location loc, LLVM::LLVMStructType llvmStructType, ArrayAttr arrayAttr)
    {
        mlir::Value structVal = rewriter.create<LLVM::UndefOp>(loc, llvmStructType);

        auto typesRange = llvmStructType.getBody();

        auto position = 0;
        for (auto item : arrayAttr.getValue())
        {
            auto llvmType = typesRange[position];

            // DO NOT Replace with LLVM::ConstantOp - to use AddressOf for global symbol names
            auto itemValue = rewriter.create<mlir::arith::ConstantOp>(loc, llvmType, cast<mlir::TypedAttr>(item));
            structVal = rewriter.create<LLVM::InsertValueOp>(loc, structVal, itemValue, MLIRHelper::getStructIndex(rewriter, position++));
        }

        return structVal;
    }

    mlir::Value getTupleFromArrayAttr(Location loc, mlir_ts::ConstTupleType originalType, LLVM::LLVMStructType llvmStructType,
                                      ArrayAttr arrayAttr)
    {
        mlir::Value tupleVal = rewriter.create<LLVM::UndefOp>(loc, llvmStructType);

        auto typesRange = llvmStructType.getBody();

        auto position = 0;
        for (auto item : arrayAttr.getValue())
        {
            auto type = originalType.getType(position);

            auto llvmType = typesRange[position];
            if (auto unitAttr = dyn_cast<UnitAttr>(item))
            {
                LLVM_DEBUG(llvm::dbgs() << "!! Unit Attr is type of '" << llvmType << "'\n");

                // An unspecified field is zero rather than undef. It is read - an iterator's final
                // `{ value: undefined, done: true }` is this constant - and under reference
                // counting the tuple is retained as a whole before anything writes the field (a
                // generator's state object is built exactly this way), and walking an undef
                // pointer to reach its header is undefined behaviour, which the optimizer is
                // entitled to - and does - fold the whole caller away for.
                mlir::Value itemValue = rewriter.create<LLVM::ZeroOp>(loc, llvmType).getResult();

                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemValue, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else if (auto stringAttr = dyn_cast<StringAttr>(item))
            {
                OpBuilder::InsertionGuard guard(rewriter);

                // (`{ i: Symbol("q") }`: a symbol, not its name's text, #2258)
                auto itemVal = isa<mlir_ts::SymbolType>(MLIRHelper::stripLiteralType(type))
                                   ? getOrCreateGlobalSymbol(stringAttr.getValue())
                                   : getOrCreateGlobalString(stringAttr.getValue().str());

                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemVal, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
            {
                llvm_unreachable("not used.");
                /*
                auto subArrayAttr = dyn_cast<ArrayAttr>(item);

                MLIRTypeHelper mth(rewriter.getContext());
                auto arrayType = mth.convertConstArrayTypeToArrayType(constArrayType);

                LLVM_DEBUG(llvm::dbgs() << "\n!! llvmType: " << llvmType << "\n";);

                OpBuilder::InsertionGuard guard(rewriter);

                auto itemVal =
                    getReadOnlyRTArray(loc, mlir::cast<mlir_ts::ArrayType>(arrayType), subArrayAttr);
                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemVal, MLIRHelper::getStructIndex(rewriter, position++));
                */
            }
            else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
            {
                auto subArrayAttr = dyn_cast<ArrayAttr>(item);

                OpBuilder::InsertionGuard guard(rewriter);

                auto itemVal = getReadOnlyRTArray(loc, arrayType, subArrayAttr);
                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemVal, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                auto subArrayAttr = dyn_cast<ArrayAttr>(item);

                OpBuilder::InsertionGuard guard(rewriter);

                auto subTupleVal = getTupleFromArrayAttr(loc, constTupleType, mlir::cast<LLVM::LLVMStructType>(llvmType), subArrayAttr);

                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, subTupleVal, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                auto subArrayAttr = dyn_cast<ArrayAttr>(item);

                OpBuilder::InsertionGuard guard(rewriter);

                ::typescript::MLIRTypeHelper mth(rewriter.getContext(), compileOptions);

                auto subTupleVal =
                    getTupleFromArrayAttr(loc, cast<mlir_ts::ConstTupleType>(mth.convertTupleTypeToConstTupleType(constTupleType)),
                                          mlir::cast<LLVM::LLVMStructType>(llvmType), subArrayAttr);

                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, subTupleVal, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else if (auto flatSymbRef = dyn_cast<mlir::FlatSymbolRefAttr>(item))
            {
                auto itemValue = rewriter.create<LLVM::AddressOfOp>(loc, llvmType, flatSymbRef);                
                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemValue, MLIRHelper::getStructIndex(rewriter, position++));
            }
            else
            {
                // DO NOT Replace with LLVM::ConstantOp - to use AddressOf for global symbol names
                auto itemValue = rewriter.create<LLVM::ConstantOp>(loc, llvmType, item);
                tupleVal = rewriter.create<LLVM::InsertValueOp>(loc, tupleVal, itemValue, MLIRHelper::getStructIndex(rewriter, position++));
            }
        }

        return tupleVal;
    }

    mlir::Value getOrCreateGlobalTuple(mlir_ts::ConstTupleType originalType, LLVM::LLVMStructType llvmStructType, ArrayAttr arrayAttr)
    {
        auto varName = calc_hash_value(arrayAttr, llvmStructType, "tp_");
        return getOrCreateGlobalTuple(originalType, llvmStructType, varName, arrayAttr);
    }

    mlir::Value getOrCreateGlobalTuple(mlir_ts::ConstTupleType originalType, LLVM::LLVMStructType llvmStructType, StringRef name,
                                       ArrayAttr arrayAttr)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);
        auto llvmIndexType = typeConverter->convertType(th.getIndexType());

        auto pointerType = th.getPtrType();

        // Create the global at the entry of the module.
        LLVM::GlobalOp global;
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast(parentModule.getBody());

            global = createGlobal(loc, llvmStructType, true, LLVM::Linkage::Internal, name, mlir::Attribute{});

            setStructWritingPoint(global);

            auto tupleVal = getTupleFromArrayAttr(loc, originalType, llvmStructType, arrayAttr);
            rewriter.create<LLVM::ReturnOp>(loc, ValueRange{tupleVal});
        }

        // Get the pointer to the first character in the global string.
        mlir::Value globalPtr = rewriter.create<LLVM::AddressOfOp>(loc, global);
        mlir::Value cst0 = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, th.getIndexAttrValue(llvmIndexType, 0));
        return rewriter.create<LLVM::GEPOp>(loc, pointerType, global.getType(), globalPtr, ArrayRef<mlir::Value>({cst0}));
    }

    // headerNonNull: an array whose header is known not to be null (ARRAY_HEADER_NONNULL_ATTR_NAME), whose data is read
    // with no empty-array select
    mlir::Value GetAddressOfArrayElement(mlir::Type elementType, mlir::Type arrayOrStringOrTupleMlirTSType, mlir::Value arrayOrStringOrTuple, mlir::Value index, bool headerNonNull = false)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        CodeLogicHelper clh(op, rewriter);

        auto loc = op->getLoc();

        auto ptrType = th.getPtrType();
        auto llvmElementType = tch.convertType(elementType);

        auto dataPtr = arrayOrStringOrTuple;
        if (isa<mlir_ts::ArrayType>(arrayOrStringOrTupleMlirTSType))
        {
            // extract pointer from struct
            ArrayLayout layout(op, rewriter, typeConverter, compileOptions);
            auto arrayType = cast<mlir_ts::ArrayType>(arrayOrStringOrTupleMlirTSType);
            dataPtr = headerNonNull ? layout.dataOfNonNull(arrayType, arrayOrStringOrTuple)
                                    : layout.data(arrayType, arrayOrStringOrTuple);
        }

        auto addr = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, dataPtr, ArrayRef<LLVM::GEPArg>{index});
        return addr;
    }

    mlir::Value GetAddressOfStructElement(mlir::Type objectRefType, mlir::Value arrayOrStringOrTuple, int32_t index)
    {
        // index of struct MUST BE 32 bit
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto globalPtr = arrayOrStringOrTuple;

        auto elementType = MLIRHelper::getElementTypeOrSelf(objectRefType);
        if (!elementType)
        {
            return mlir::Value();
        }

        auto llvmElementType = tch.convertType(elementType);

        LLVM_DEBUG(llvm::dbgs() << "\n!! GetAddressOfStructElement: index #" << index << " type - " << elementType << " llvm: " << llvmElementType << "\n";);

        auto addr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, globalPtr, ArrayRef<LLVM::GEPArg>{0, index});
        return addr;
    }

    mlir::Value GetAddressOfPointerOffset(mlir::Type elementType, mlir::Value refValue, mlir::Value index)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto llvmElementType = tch.convertType(elementType);

        LLVM_DEBUG(llvm::dbgs() << "\n!! GetAddressOfPointerOffset: index #" << index << " type - " << elementType << " llvm: " << llvmElementType << "\n";);

        auto loc = op->getLoc();
        auto addr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, refValue, ValueRange{index});
        return addr;
    }
};

} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPER_H_
