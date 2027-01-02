// Cast-family methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"
#include "TypeScript/MLIRLogic/MLIRRTTIHelperVC.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"

// the RTTI helper undefines it on the way out
#undef DEBUG_TYPE
#define DEBUG_TYPE "mlir"

namespace typescript
{
namespace mlirgen
{

    // A type's name in a message of the source made for a cast: inside a string literal, so its quotes and
    // backslashes escaped (a literal type's quotes ended the string, and the source did not parse), and cut short
    // (a type of 457K fields printed into the source twice took minutes).
    static std::wstring nameInGeneratedString(StringRef name)
    {
        constexpr size_t MaxLength = 256;
        std::string escaped;
        for (auto c : name.take_front(MaxLength))
        {
            if (c == '"' || c == '\\')
            {
                escaped.push_back('\\');
                escaped.push_back(c);
            }
            else if (c == '\n' || c == '\r')
            {
                escaped.push_back(' ');
            }
            else
            {
                escaped.push_back(c);
            }
        }

        if (name.size() > MaxLength)
        {
            escaped.append("...");
        }

        return stows(escaped);
    }

    // Field list for the clone made when a tuple/object value can't be cast to an
    // interface as-is (field types need coercion, e.g. si32 -> number, or a
    // func-typed field vs a method's funcType). The clone MUST keep the SOURCE
    // tuple's field order: the interface vtable's field-offset slots and any
    // methods compiled against the original object layout (in particular in
    // another module) address fields by byte offset, so reordering to interface
    // member order (methods-first, per InterfaceInfo::getTupleTypeFields)
    // silently reads/writes the wrong slots at runtime. Only the TYPES are taken
    // from the interface; interface-only members are appended after the source
    // fields. A function the interface can't call with the object as its `this`
    // (a closure, see MLIRTypeHelper::isObjectFieldFunctionWithoutThis) keeps its
    // own type: cast to the interface's it would lose its captures. Its slot calls a
    // thunk reading the field instead (mlirGenObjectVirtualTableDefinitionForInterface).
    // ...unless its type is not the member's, nor one the slot's thunk converts (`matches` says: an s32 result for a
    // number, isResultWideningFieldFunction, TSLANG 208). Then the clone's field is a function value of the member's
    // type, without its `this` (a type literal's field, as `{ produce: () => number }` has), which the cast into the
    // clone adapts the function to (fewerParametersThunk, functionValueAdapter).
    static mlir::LogicalResult getInterfaceCloneFields(mlir::ArrayRef<mlir_ts::FieldInfo> srcFields,
                                                       InterfaceInfo::TypePtr interfaceInfo, mlir::MLIRContext *context,
                                                       SmallVector<mlir_ts::FieldInfo> &fields,
                                                       llvm::function_ref<bool(mlir::Type, mlir::Type)> matches)
    {
        // an interface not declared (yet) has no fields to clone
        if (!interfaceInfo)
        {
            return mlir::failure();
        }

        SmallVector<mlir_ts::FieldInfo> interfaceFields;
        if (mlir::failed(interfaceInfo->getTupleTypeFields(interfaceFields, context)))
        {
            return mlir::failure();
        }

        for (auto &origField : srcFields)
        {
            auto interfaceField =
                std::find_if(interfaceFields.begin(), interfaceFields.end(),
                             [&](auto &item) { return item.id == origField.id; });
            auto keepsOwnType = interfaceField != interfaceFields.end()
                && isa<mlir_ts::FunctionType>(interfaceField->type)
                && MLIRTypeHelper::isObjectFieldFunctionWithoutThis(origField.type);
            if (keepsOwnType && !matches(origField.type, interfaceField->type))
            {
                auto memberType = cast<mlir_ts::FunctionType>(interfaceField->type);
                mlir::ArrayRef<mlir::Type> inputs = memberType.getInputs();
                if (!inputs.empty() && isa<mlir_ts::OpaqueType>(inputs.front()))
                {
                    inputs = inputs.drop_front();
                }

                auto valueType =
                    mlir_ts::HybridFunctionType::get(context, inputs, memberType.getResults(), memberType.isVarArg());
                fields.push_back(mlir_ts::FieldInfo{origField.id, valueType, origField.isConditional, origField.accessLevel});
                continue;
            }

            fields.push_back(interfaceField != interfaceFields.end() && !keepsOwnType ? *interfaceField : origField);
            // (an `n?: number` as the optional a literal made for the interface stores, getTypeByFieldNameFromReceiverType)
            if (interfaceField != interfaceFields.end() && !keepsOwnType && interfaceField->isConditional)
            {
                fields.back().type = MLIRTypeHelper::storageTypeOfOptionalMember(interfaceField->type);
            }
        }

        for (auto &interfaceField : interfaceFields)
        {
            if (std::find_if(fields.begin(), fields.end(),
                             [&](auto &item) { return item.id == interfaceField.id; }) == fields.end())
            {
                // the source has no field of this name at all - only reachable for a
                // conditional (`?`) interface member (getVirtualTable's resolveField
                // already rejects a missing non-conditional one, failing
                // canCastTupleToInterface before this clone path even runs). Match the
                // convention InterfaceSymbolRefOp's `optional` slot-count check already
                // relies on for the non-clone path (see 00interface_optional_cast_order.ts):
                // the field is simply ABSENT from the storage tuple, not present with a
                // placeholder value - so skip it here rather than appending it. Appending it
                // with any value/type would desync the clone's field COUNT from what
                // interfaceVTableNameForObject's slot-index math and the interface's runtime
                // "is this slot within the actual object's tuple size" check expect.
                if (interfaceField.isConditional)
                {
                    continue;
                }

                fields.push_back(interfaceField);
            }
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::selectFieldsValues(mlir::Location location, SmallVector<mlir::Value> &values, mlir::Value value,
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, bool filterSpecialCases, const GenContext &genContext, bool errorAsWarning)
    {
        auto count = 0;
        for (auto [index, fieldInfo] : enumerate(fields))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! processing #" << index << " field [" << fieldInfo.id << "]\n";);           

            if (filterSpecialCases)
            {
                // filter out special fields
                if (auto strAttr = dyn_cast_or_null<mlir::StringAttr>(fieldInfo.id)) 
                {
                    if (strAttr.getValue().starts_with(".")) {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! --filtered #" << index << " field [" << fieldInfo.id << "]\n";);           
                        continue;
                    }
                }
            }

            count ++;            

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, fieldInfo.id);
            // TODO: implement conditional
            auto propertyAccess = mlirGenPropertyAccessExpressionLogic(location, value, false, cl, genContext); 
            EXIT_IF_FAILED_OR_NO_VALUE(propertyAccess)

            auto value = V(propertyAccess);
            if (value.getType() != fieldInfo.type)
            {
                CAST(value, location, fieldInfo.type, value, genContext)
            }

            values.push_back(value);
        }

        if (count != values.size())
        {
            emitError(location) << TSLANG_CODE(20321)
                << "count of fields (" << count << ") in destination is not matching to '" << to_print(value.getType()) << "'";            
            return mlir::failure();
        }

        return mlir::success();
    }      

    // the value of a field the source does not have, when the field's type admits undefined: `v?: T`
    // is optional<T>, and `v?: any` stays any (any | undefined is any) - both read as undefined
    mlir::Value MLIRGenImpl::absentFieldValue(mlir::Location location, mlir::Type fieldType, const GenContext &genContext)
    {
        if (isa<mlir_ts::OptionalType>(fieldType))
        {
            return builder.create<mlir_ts::OptionalUndefOp>(location, fieldType);
        }

        // `msg?: undefined` is a field of the type `undefined` (an optional undefined is undefined): absent, it is that
        // ("field "msg" can't be found in tuple '{valid:boolean}'")
        if (isa<mlir_ts::UndefinedType>(fieldType))
        {
            return builder.create<mlir_ts::UndefOp>(location, fieldType);
        }

        if (isa<mlir_ts::AnyType>(fieldType))
        {
            auto undefValue = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
            auto result = cast(location, fieldType, undefValue, genContext);
            return result.failed() ? mlir::Value() : V(result);
        }

        return mlir::Value();
    }

    // Is there a value for an element a union's member lacks, when the union is cast to a longer member
    // (castFromUnion, USER RULING 2026-11-27)? What absentFieldValue makes of a type that admits undefined, 0 of a
    // number, false of a boolean, "" of a string under strict null checks and null without them, null of a class, an
    // interface or an array without strict null checks, and undefined or null of a union that has it. Nothing for
    // any other type - an object literal's, which is a value, or an array under strict null checks: the cast is a
    // compile error.
    bool MLIRGenImpl::hasElementFill(mlir::Type type)
    {
        if (isa<mlir_ts::OptionalType, mlir_ts::UndefinedType, mlir_ts::AnyType, mlir_ts::NumberType, mlir_ts::BooleanType,
                mlir_ts::StringType, mlir::IntegerType, mlir::FloatType>(type))
        {
            return true;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            return llvm::any_of(unionType.getTypes(),
                                [](mlir::Type member) { return isa<mlir_ts::UndefinedType, mlir_ts::NullType>(member); });
        }

        return !compileOptions.strictNullChecks && isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType>(type);
    }

    // ...and the value itself (TypeScript reads undefined there, which a number or a string can't hold here)
    mlir::Value MLIRGenImpl::elementFillValue(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        if (auto absent = absentFieldValue(location, type, genContext))
        {
            return absent;
        }

        if (isa<mlir_ts::NumberType>(type))
        {
            return builder.create<mlir_ts::ConstantOp>(location, type, builder.getF64FloatAttr(0.0));
        }

        if (isa<mlir::IntegerType>(type))
        {
            return builder.create<mlir_ts::ConstantOp>(location, type, builder.getIntegerAttr(type, 0));
        }

        if (isa<mlir::FloatType>(type))
        {
            return builder.create<mlir_ts::ConstantOp>(location, type, builder.getFloatAttr(type, 0.0));
        }

        if (isa<mlir_ts::BooleanType>(type))
        {
            return builder.create<mlir_ts::ConstantOp>(location, type, builder.getBoolAttr(false));
        }

        if (isa<mlir_ts::StringType>(type) && compileOptions.strictNullChecks)
        {
            return builder.create<mlir_ts::ConstantOp>(location, type, getStringAttr(""));
        }

        if (!hasElementFill(type))
        {
            return mlir::Value();
        }

        // undefined of a union that has it; else null
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        mlir::Value nothing;
        if (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::UndefinedType>(member); }))
        {
            nothing = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
        }
        else
        {
            nothing = builder.create<mlir_ts::NullOp>(location, getNullType());
        }

        auto result = cast(location, type, nothing, genContext);
        return result.failed() ? mlir::Value() : V(result);
    }

    ValueOrLogicalResult MLIRGenImpl::mapTupleToFields(mlir::Location location, SmallVector<mlir::Value> &values, mlir::Value value, mlir_ts::TupleType srcTupleType,
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, bool filterSpecialCases, const GenContext &genContext, bool errorAsWarning)
    {
        // a union's member made a longer member (castFromUnion): its missing elements filled - its own, not those of
        // a tuple in an element of it, which this casts in turn (the first mapping takes it)
        auto fillAbsent = fillAbsentTupleElements;
        fillAbsentTupleElements = false;

        auto count = 0;
        for (auto [index, fieldInfo] : enumerate(fields))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! processing #" << index << " field [" << fieldInfo.id << "]\n";);           

            if (filterSpecialCases)
            {
                // filter out special fields
                if (auto strAttr = dyn_cast_or_null<mlir::StringAttr>(fieldInfo.id)) 
                {
                    if (strAttr.getValue().starts_with(".")) {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! --filtered #" << index << " field [" << fieldInfo.id << "]\n";);           
                        continue;
                    }
                }
            }

            count ++;
            if (fieldInfo.id == mlir::Attribute() || (index < srcTupleType.size() && srcTupleType.getFieldInfo(index).id == mlir::Attribute()))
            {
                if (index >= srcTupleType.size())
                {
                    if (auto undefVal = fillAbsent ? elementFillValue(location, fieldInfo.type, genContext)
                                                   : absentFieldValue(location, fieldInfo.type, genContext))
                    {
                        values.push_back(undefVal);
                        continue;
                    }

                    // (it was read past the tuple's end, and failed with nothing said: "failed statement")
                    emitError(location) << TSLANG_CODE(20322) << "element " << index << " of '"
                                        << to_print(mlir_ts::TupleType::get(builder.getContext(), fields))
                                        << "' is not in tuple '" << to_print(srcTupleType) << "'";
                    return mlir::failure();
                }

                // (an element of an alias that holds itself, held alike in both: its box as it is)
                if (srcTupleType.getFieldInfo(index).type == fieldInfo.type && MLIRTypeHelper::boxedAliasBody(fieldInfo.type))
                {
                    values.push_back(builder.create<mlir_ts::ExtractPropertyOp>(location, fieldInfo.type, value,
                                                                                MLIRHelper::getStructIndex(builder, index)));
                    continue;
                }

                MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, builder.getI32IntegerAttr(index));
                auto value = cl.Tuple(srcTupleType, true);
                VALIDATE(value, location)
                // (read out of the box it is held in, put in one again: recursiveAliasTupleElement; one member of a union, the
                // union: `c ? [1, s] as [number, string] : ["x", s] as [string, string]`, #2974)
                if (MLIRTypeHelper::boxedAliasBody(fieldInfo.type)
                    || (isa<mlir_ts::UnionType>(fieldInfo.type) && value.getType() != fieldInfo.type))
                {
                    CAST(value, location, fieldInfo.type, value, genContext)
                }

                values.push_back(value);
            }
            else
            {
                // access by field name
                auto fieldIndex = srcTupleType.getIndex(fieldInfo.id);
                if (fieldIndex < 0)
                {
                    if (auto undefVal = absentFieldValue(location, fieldInfo.type, genContext))
                    {
                        values.push_back(undefVal);
                        continue;
                    }

                    if (errorAsWarning)
                    {
                        emitWarning(location) << TSLANG_CODE(20323)
                            << "field " << fieldInfo.id << " can't be found in tuple '" << to_print(srcTupleType) << "'";

                        // add undefined value
                        auto undefVal = builder.create<mlir_ts::UndefOp>(location, fieldInfo.type);
                        values.push_back(undefVal);
                        continue;
                    }
                    
                    // an object with accessors given to a type literal's `get foo()` / `set foo(v)`, which is a field:
                    // a copy of it could not call the setter (TSLANG 167)
                    if (auto fieldName = dyn_cast<mlir::StringAttr>(fieldInfo.id);
                        fieldName
                        && (srcTupleType.getIndex(MLIRHelper::TupleFieldName((llvm::Twine("get_") + fieldName.getValue()).str(), builder.getContext())) >= 0
                            || srcTupleType.getIndex(MLIRHelper::TupleFieldName((llvm::Twine("set_") + fieldName.getValue()).str(), builder.getContext())) >= 0))
                    {
                        emitError(location) << TSLANG_CODE(20324) << "an object whose '" << fieldName.getValue()
                                            << "' is an accessor can't be given to a type literal, where '"
                                            << fieldName.getValue()
                                            << "' is a field its accessors would not be called through: declare the "
                                               "type as an interface";
                        return mlir::failure();
                    }

                    emitError(location) << TSLANG_CODE(20325)
                        << "field " << fieldInfo.id << " can't be found in tuple '" << to_print(srcTupleType) << "'";
                    return mlir::failure();
                }

                MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, fieldInfo.id);
                // TODO: implement conditional
                auto propertyAccess = mlirGenPropertyAccessExpressionLogic(location, value, false, cl, genContext); 
                EXIT_IF_FAILED_OR_NO_VALUE(propertyAccess)

                auto value = V(propertyAccess);
                if (value.getType() != fieldInfo.type)
                {
                    // `{ d: 5 }` for a `{ d: string }` was converted as `<string>5` is (#2833)
                    if (mlir::failed(checkOtherPrimitive(location, value.getType(), fieldInfo.type, genContext)))
                    {
                        return mlir::failure();
                    }

                    CAST(value, location, fieldInfo.type, value, genContext)
                }

                values.push_back(value);
            }
        }

        if (count != values.size())
        {
            emitError(location) << TSLANG_CODE(20321)
                << "count of fields (" << count << ") in destination is not matching to '" << to_print(srcTupleType) << "'";            
            return mlir::failure();
        }

        return mlir::success();
    }    

    // A tuple literal folded to a constant keeps each array in it as a static header over constant
    // data, so `pop`, `length =` and element writes changed a constant global and `push` reallocated
    // one (#479). It is rebuilt here as a tuple whose arrays are heap copies, made from the
    // literal's attributes the way castConstArrayToArray makes a nested array literal; a nested
    // tuple literal holding an array is rebuilt in turn. Returns no value for anything else.
    ValueOrLogicalResult MLIRGenImpl::copyArraysOfConstTuple(mlir::Location location, mlir::Value value,
        mlir_ts::ConstTupleType constTupleType, const GenContext &genContext)
    {
        auto constOp = value.getDefiningOp<mlir_ts::ConstantOp>();
        auto fieldAttrs = constOp ? dyn_cast<mlir::ArrayAttr>(constOp.getValue()) : mlir::ArrayAttr();
        if (!fieldAttrs || fieldAttrs.size() != constTupleType.size() || !MLIRTypeHelper::constTupleHoldsArray(constTupleType))
        {
            return mlir::Value();
        }

        SmallVector<mlir::Value> values;
        for (auto [index, fieldInfo] : enumerate(constTupleType.getFields()))
        {
            auto fieldAttr = dyn_cast<mlir::ArrayAttr>(fieldAttrs[index]);
            mlir::Value literal;
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(fieldInfo.type); arrayType && fieldAttr)
            {
                literal = builder.create<mlir_ts::ConstantOp>(
                    location, getConstArrayType(arrayType.getElementType(), fieldAttr.size()), fieldAttr);
            }
            else if (MLIRTypeHelper::constTupleHoldsArray(fieldInfo.type) && fieldAttr)
            {
                literal = builder.create<mlir_ts::ConstantOp>(
                    location, mth.convertTupleTypeToConstTupleType(fieldInfo.type), fieldAttr);
            }

            if (!literal)
            {
                MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, builder.getI32IntegerAttr(index));
                auto fieldValue = cl.Tuple(constTupleType, true);
                VALIDATE(fieldValue, location)
                values.push_back(fieldValue);
                continue;
            }

            CAST_A(copied, location, mth.convertConstTupleTypeToTupleType(fieldInfo.type), literal, genContext);
            values.push_back(copied);
        }

        auto tupleType = mlir::cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(constTupleType));
        return V(builder.create<mlir_ts::CreateTupleOp>(location, tupleType, values));
    }

    ValueOrLogicalResult MLIRGenImpl::castTupleToTuple(mlir::Location location, mlir::Value value, mlir_ts::TupleType srcTupleType, 
        ArrayRef<mlir_ts::FieldInfo> fields, const GenContext &genContext, bool errorAsWarning)
    {
        // `[undefined, ""] as [never, string]`: a `never` element holds no value, and storing one crashed the
        // lowering (an LLVM `void` in a struct)
        for (auto &field : fields)
        {
            if (isa<mlir_ts::NeverType>(field.type))
            {
                emitError(location) << TSLANG_CODE(20326) << "a tuple element of type 'never' can't hold a value: '" << to_print(srcTupleType)
                                    << "' to '" << to_print(mlir_ts::TupleType::get(builder.getContext(), fields)) << "'";
                return mlir::failure();
            }
        }

        // An object literal whose methods use variables of the function around it reaches them through a hidden
        // field of its own (`.captured`), read off `this`. Copied into a type with methods but not that field
        // (`run({ m() { n = 5; } })` for `run(o: { m(): void })`), its methods were called with the copy as `this`
        // and read past its end (a crash at run time). An interface takes the object itself, and works.
        auto isNamed = [](mlir_ts::FieldInfo field, StringRef name) {
            auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(field.id);
            return nameAttr && nameAttr.getValue() == name;
        };
        auto isMethod = [](mlir_ts::FieldInfo field) {
            auto funcType = dyn_cast<mlir_ts::FunctionType>(field.type);
            auto thisType = funcType && funcType.getNumInputs() > 0 ? funcType.getInput(0) : mlir::Type();
            auto objectType = dyn_cast_or_null<mlir_ts::ObjectType>(thisType);
            return isa_and_nonnull<mlir_ts::OpaqueType>(thisType)
                || (objectType && isa<mlir_ts::ObjectStorageType>(objectType.getStorageType()));
        };
        // ...and into the type of another literal, which has captures of its own: that one's box was read, and released, as this
        // one's (#2964). The arrows of such a program's literals are closures in their fields (markClosureMembers)
        auto capturedOf = [&](ArrayRef<mlir_ts::FieldInfo> ofFields) {
            auto found = llvm::find_if(ofFields, [&](auto field) { return isNamed(field, CAPTURED_NAME); });
            return found != ofFields.end() ? found->type : mlir::Type();
        };
        if (capturedOf(fields) && capturedOf(srcTupleType.getFields()) != capturedOf(fields))
        {
            noteLiteralsHoldClosures();
        }

        if (llvm::any_of(srcTupleType.getFields(), [&](auto field) { return isNamed(field, CAPTURED_NAME); })
            && llvm::none_of(fields, [&](auto field) { return isNamed(field, CAPTURED_NAME); })
            && llvm::any_of(fields, isMethod))
        {
            emitError(location) << TSLANG_CODE(20327) << "an object literal whose methods use variables of the function around it can't be "
                                   "copied to '"
                                << to_print(mlir_ts::TupleType::get(builder.getContext(), fields))
                                << "': its methods would lose them. Declare that type as an interface, which takes the "
                                   "object itself";
            return mlir::failure();
        }

        // to a tuple ending in a rest element (`[name: string, ...nums: number[]]`, #2018) from one of elements: its
        // elements before that one, then an array of the others
        if (!fields.empty() && fields.back().isRest && !(srcTupleType.size() > 0 && srcTupleType.getFields().back().isRest)
            && srcTupleType.size() >= fields.size() - 1 && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(value.getType()))
        {
            // (a constant one, `[1, 2, 3]`: as the tuple it is)
            if (isa<mlir_ts::ConstTupleType>(value.getType()))
            {
                CAST(value, location, srcTupleType, value, genContext);
            }

            auto fixedCount = fields.size() - 1;
            auto restArrayType = mlir::cast<mlir_ts::ArrayType>(fields.back().type);
            SmallVector<mlir::Value> elements;
            SmallVector<mlir::Value> restElements;
            // a tuple just made, of nothing else (`["w", 1, 2]`): its elements themselves, which it would hold as well
            // (-mm=own: "a value takes a second reference")
            auto madeTuple = value.getDefiningOp<mlir_ts::CreateTupleOp>();
            if (madeTuple && (!value.use_empty() || madeTuple.getItems().size() != srcTupleType.size()))
            {
                madeTuple = mlir_ts::CreateTupleOp();
            }

            for (auto index = 0U; index < srcTupleType.size(); index++)
            {
                mlir::Value element = madeTuple
                    ? madeTuple.getItems()[index]
                    : V(builder.create<mlir_ts::ExtractPropertyOp>(location, srcTupleType.getFieldInfo(index).type, value,
                                                                    builder.getDenseI64ArrayAttr({(int64_t)index})));
                auto fixed = index < fixedCount;
                CAST_A(castElement, location, fixed ? fields[index].type : restArrayType.getElementType(), element, genContext);
                (fixed ? elements : restElements).push_back(castElement);
            }

            // (an array of them, as a rest parameter's)
            mlirGenRetainCaptured(location, restElements);
            elements.push_back(builder.create<mlir_ts::CreateArrayOp>(location, restArrayType, restElements));
            // (-mm=own: built in a slot, as a literal of values that own blocks is, mlirGenCreateTuple)
            SmallVector<mlir_ts::FieldInfo> restFields(fields.begin(), fields.end());
            auto restTuple = compileOptions.memoryModel == MemoryModelOwn
                ? createTupleInSlot(location, restFields, elements, genContext)
                : ValueOrLogicalResult(V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(restFields), elements)));
            if (madeTuple)
            {
                madeTuple->erase();
            }

            return restTuple;
        }

        SmallVector<mlir::Value> values;

        // a union's member made the target (castFromUnion), its missing elements filled when it is shorter
        // (mapTupleToFields takes that)
        auto unionMember = castingUnionMember;
        castingUnionMember = false;
        auto result = mapTupleToFields(location, values, value, srcTupleType, fields, false, genContext, errorAsWarning);
        if (mlir::failed(result))
        {
            return mlir::failure();
        }

        SmallVector<::mlir::typescript::FieldInfo> fieldsForTuple;
        fieldsForTuple.append(fields.begin(), fields.end());

        // -mm=own: a string read out of the source's fields (`const p: { n: number; name: string } = u`, where `u`'s
        // `n` is an s32) is the source's, and the new tuple would hold a borrow of it: "a value that borrows a field
        // cannot be stored". Strings are values: the new tuple takes a copy of each (TSLANG 211), is built in a slot, as an
        // own tuple literal of new values is (createTupleInSlot), and goes into a local of its own (ownedTemporaryLocal),
        // so it can be stored and moved, or only read (`take(u)` of a callee that borrows it). Another field that holds a
        // block - an object, an array - cannot be copied, and stays a borrow, refused where it is stored.
        // (not of a literal being made - a constant, a tuple just made (`<Entry>[key, value]`), or one built in its slot
        // that only now takes its type, `[{ a: "x", c: "" }, { a: "y", c: 0 }]` re-made as the common record: its fields
        // are its own, given on as they were. A named `const` built in its slot is read with OWNED_RESULT_NAMED: a
        // variable, whose fields are borrowed)
        // (not of a union's member made the target either: it stays a borrow of the union - what it reads of the
        // member and constants -, as the member that already is the target is, which the same `?:` of the cast gives:
        // one branch owned and the other borrowed is a merge -mm=own cannot settle)
        auto sourceLoad = value.getDefiningOp<mlir_ts::LoadOp>();
        auto sourceSlot = sourceLoad ? sourceLoad.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto literalSource = value.getDefiningOp<mlir_ts::ConstantOp>() || value.getDefiningOp<mlir_ts::CreateTupleOp>() ||
                             (sourceSlot && !sourceSlot->hasAttr(OWNED_LOCAL_ATTR_NAME) && sourceSlot.getInitializer() &&
                              sourceSlot.getInitializer().getDefiningOp<mlir_ts::ConstantOp>() &&
                              !sourceLoad->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME));
        if (compileOptions.memoryModel == MemoryModelOwn && !literalSource && !unionMember && canMakeOwnedTemporaryLocal(genContext))
        {
            // a string read out of the source is copied; every other field that holds a block has to be a new value or
            // constant data, or the local would release what the source still holds: the tuple stays a borrow then
            auto isStringRead = [](mlir::Value value) {
                return isa<mlir_ts::StringType>(value.getType())
                    && isa_and_nonnull<mlir_ts::LoadOp, mlir_ts::ExtractPropertyOp>(value.getDefiningOp());
            };
            auto ownable = llvm::all_of(values, [&](mlir::Value value) {
                return isStringRead(value) || !mth.ownsHeapMemory(location, value.getType())
                    || own_facts::isConstantData(value)
                    || (value.getDefiningOp() && own_facts::isFresh(value) && !own_facts::isLiteral(value.getDefiningOp())
                        && !mth.isAnyFunctionType(value.getType()));
            });

            auto copied = false;
            for (auto &value : values)
            {
                if (ownable && isStringRead(value))
                {
                    auto copy = builder.create<mlir_ts::StringCopyOp>(location, value.getType(), value);
                    copy->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    value = copy;
                    copied = true;
                }
            }

            if (copied)
            {
                auto built = createTupleInSlot(location, fieldsForTuple, values, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(built)
                return ownedTemporaryLocal(location, V(built), genContext);
            }
        }

        auto tuple = builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fieldsForTuple), values);
        if (unionMember)
        {
            tuple->setAttr(OWN_UNION_MEMBER_TUPLE_ATTR_NAME, builder.getUnitAttr());
        }

        return V(tuple);
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceWithSettingFields(mlir::Location location, mlir_ts::ClassType classType, 
        ArrayRef<mlir_ts::FieldInfo> fields, ArrayRef<mlir::Value> values, const GenContext &genContext)
    {
        // An object literal given a class's type sets the fields; no constructor of the class runs for it. One
        // with no parameters to give still does, as before (its field initializers). One that needs arguments
        // (`constructor(public x: number, public y: number)`) was called with none, and the failure was not seen:
        // the compiler crashed (TSLANG 174).
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        auto constructorNeedsArguments = false;
        if (classInfo && !classInfo->isValue)
        {
            if (auto *constructorInfo = classInfo->findMethod(CONSTRUCTOR_NAME); constructorInfo && constructorInfo->funcType)
            {
                auto inputs = constructorInfo->funcType.getInputs();
                constructorNeedsArguments = inputs.size() > 1 && llvm::any_of(inputs.drop_front(), [](mlir::Type type) {
                    return !isa<mlir_ts::OptionalType>(type);
                });
            }
        }

        mlir::Value newInstanceOfClass;
        if (constructorNeedsArguments)
        {
            newInstanceOfClass = NewClassInstanceAsMethodCallOp(location, classInfo, true, genContext);
            if (!newInstanceOfClass)
            {
                return mlir::failure();
            }

            markAtomicInstanceShared(location, classInfo, newInstanceOfClass);
        }
        else
        {
            SmallVector<mlir::Value, 4> operands;
            auto newInstance = NewClassInstance(location, classType, operands, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(newInstance)
            newInstanceOfClass = V(newInstance);
        }
        
        auto valueIndex = 0;
        for (auto fieldInfo : fields)
        {
            // filter out special fields
            if (auto strAttr = dyn_cast_or_null<mlir::StringAttr>(fieldInfo.id)) 
            {
                if (strAttr.getValue().starts_with(".")) {
                    continue;
                }
            }            

            auto value = values[valueIndex];

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, newInstanceOfClass, fieldInfo.id);
            // TODO: implement conditional
            auto propertyAccess = mlirGenPropertyAccessExpressionLogic(location, newInstanceOfClass, false, cl, genContext); 
            EXIT_IF_FAILED_OR_NO_VALUE(propertyAccess)

            auto property = V(propertyAccess);
            if (value.getType() != fieldInfo.type)
            {
                CAST(value, location, fieldInfo.type, value, genContext)
            }

            auto result = mlirGenSaveLogicOneItem(location, property, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)

            valueIndex++;
        }

        return newInstanceOfClass;
    }

    ValueOrLogicalResult MLIRGenImpl::castTupleToClass(mlir::Location location, mlir::Value value, mlir_ts::TupleType srcTupleType, 
        ArrayRef<mlir_ts::FieldInfo> fields, mlir_ts::ClassType classType, const GenContext &genContext, bool errorAsWarning)
    {
        // `const d: { [key: string]: number } = { a: 1 }`: a dictionary holding the literal's fields
        if (dictionaryClassInfoOf(classType, genContext))
        {
            return castTupleToDictionary(location, value, srcTupleType, classType, genContext);
        }

        SmallVector<mlir::Value> values;
        
        auto result = mapTupleToFields(location, values, value, srcTupleType, fields, true, genContext, errorAsWarning);
        if (mlir::failed(result))
        {
            return mlir::failure();
        }

        return NewClassInstanceWithSettingFields(location, classType, fields, values, genContext);
    }    

    // `<C>i`, `i as C`, or narrowing by `i instanceof C`: the interface holds an object, and if that
    // object is a C, the result is that very object - asked through slot 0 of the interface's
    // vtable (INTERFACE_VTABLE_HEADER_SLOTS). If it is not (another class, or an object literal),
    // there is no C to hand back, and the cast throws, as `<C>anyValue` does. It used to build a
    // new C out of the interface's fields, which crashed the compiler for any class with a field
    // the interface does not name - `class B implements I` with a field `x` was enough.
    ValueOrLogicalResult MLIRGenImpl::castInterfaceToClass(mlir::Location location, mlir::Value value,
        mlir_ts::ClassType classType, const GenContext &genContext)
    {
        // Where every field of the class is a field of the interface, the old conversion - a new
        // C filled from the interface's fields - still answers for what is not a C, as before.
        auto fields = mlir::cast<mlir_ts::ClassStorageType>(classType.getStorageType()).getFields();
        auto interfaceInfo = getInterfaceInfoByFullName(mlir::cast<mlir_ts::InterfaceType>(value.getType()).getName().getValue());
        auto fieldsInInterface = interfaceInfo && llvm::all_of(fields, [&](auto &field) {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            return (name && name.getValue().starts_with(".")) || interfaceInfo->findField(field.id);
        });

        // narrowed by `v instanceof C` (TSLANG 164): it is a C, the test said so. The object it holds is all the cast is -
        // a borrow of v, as v is. With the way for what is not a C, never taken there, the result was a new C in one
        // branch, so -mm=own took the other for a reference of its own: a parameter `v` was kept ("cannot make the
        // callers give it up"). Not a generic class's: `v instanceof G` is true of any G<T>, which this one may not be
        auto narrowedClassInfo = getClassInfoByFullName(classType.getName().getValue());
        if (castCheckedByInstanceOf && narrowedClassInfo && !narrowedClassInfo->originClassType)
        {
            auto thisPtr = builder.create<mlir_ts::ExtractInterfaceThisOp>(location, getOpaqueType(), value);
            return ValueOrLogicalResult(builder.create<mlir_ts::CastOp>(location, classType, thisPtr));
        }

        auto classRefVal = builder.create<mlir_ts::ClassRefOp>(
            location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
        auto isInstance = mlirGenInstanceOfInterface(location, value, classRefVal, genContext);
        if (isInstance.failed_or_no_value())
        {
            return mlir::failure();
        }

        MLIRCodeLogicHelper mclh(builder, location, compileOptions);
        return mclh.conditionalValue(
            V(isInstance),
            [&]() {
                auto thisPtr = builder.create<mlir_ts::ExtractInterfaceThisOp>(location, getOpaqueType(), value);
                return ValueOrLogicalResult(builder.create<mlir_ts::CastOp>(location, classType, thisPtr));
            },
            [&](mlir::Type) {
                if (fieldsInInterface)
                {
                    return castFieldsToClass(location, value, fields, classType, genContext);
                }

                auto message = builder.create<mlir_ts::ConstantOp>(location, getStringType(),
                                                                   getStringAttr("Can't cast from interface"));
                builder.create<mlir_ts::ThrowOp>(location, message);

                if (!mlirGenRttiForType(location, message.getType()))
                {
                    emitError(location) << TSLANG_CODE(20328) << "Not supported type in throw";
                    return ValueOrLogicalResult(mlir::failure());
                }

                // not reached; the branch still needs a value of the class type
                auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                return ValueOrLogicalResult(builder.create<mlir_ts::CastOp>(location, classType, nullValue));
            });
    }

    mlir::LogicalResult MLIRGenImpl::checkNotClosureAtRunTime(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        // a function by name, made a function value: nothing to test
        for (auto current = value; current;)
        {
            auto *def = current.getDefiningOp();
            if (!def)
            {
                break;
            }

            if (auto castOp = dyn_cast<mlir_ts::CastOp>(def))
            {
                if (castOp.getIn().getDefiningOp<mlir_ts::SymbolRefOp>() && isa<mlir_ts::FunctionType>(castOp.getIn().getType()))
                {
                    return mlir::success();
                }

                current = castOp.getIn();
                continue;
            }

            break;
        }

        auto thisVal = builder.create<mlir_ts::GetThisOp>(location, getOpaqueType(), value);
        auto isBound = builder.create<mlir_ts::CastOp>(location, getBooleanType(), thisVal);
        auto ifOp = builder.create<mlir_ts::IfOp>(location, isBound, false);
        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        auto message = builder.create<mlir_ts::ConstantOp>(
            location, getStringType(),
            getStringAttr("a closure or a bound method can't be used as a plain function pointer: the pointer carries "
                          "no captured variables and no 'this'"));
        builder.create<mlir_ts::ThrowOp>(location, message);

        if (!mlirGenRttiForType(location, message.getType()))
        {
            emitError(location) << TSLANG_CODE(20328) << "Not supported type in throw";
            return mlir::failure();
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::castFieldsToClass(mlir::Location location, mlir::Value value,
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, 
        mlir_ts::ClassType classType, const GenContext &genContext, bool errorAsWarning)
    {
        SmallVector<mlir::Value> values;
        
        auto result = selectFieldsValues(location, values, value, fields, true, genContext, errorAsWarning);
        if (mlir::failed(result))
        {
            return mlir::failure();
        }

        return NewClassInstanceWithSettingFields(location, classType, fields, values, genContext);
    }

    // the strings concatenated into one new string, owned as a template's is (TSLANG 27)
    ValueOrLogicalResult MLIRGenImpl::concatStrings(mlir::Location location, ArrayRef<mlir::Value> parts)
    {
        auto stringType = getStringType();
        if (parts.empty())
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("")));
        }

        if (parts.size() == 1)
        {
            return V(parts.front());
        }

        auto concatValues = builder.create<mlir_ts::StringConcatOp>(location, stringType, parts);
        markFreshBlockOwned(location, concatValues);
        return V(concatValues);
    }

    // A tuple or an object literal made a string. String()'s form (`inspect` false), as JavaScript's
    // toString: a tuple of unnamed elements is an array, its elements joined by "," (`1,a`); an object
    // is "[object Object]". console.log's form (`inspect`): `[ 1, 'a' ]`, `{ a: 1, b: 'x' }`.
    ValueOrLogicalResult MLIRGenImpl::castTupleToString(mlir::Location location, mlir::Value value, mlir_ts::TupleType tupleType,
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, bool inspect, const GenContext &genContext)
    {
        auto stringType = getStringType();
        // `{}` is an object of no fields, not an array
        // (`t: [name: string, age: number]` is an array, and its names labels, #2342)
        auto isNamedTuple = objectTypesAreReferences && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(value.getType())
                            && isTupleOfElements(value.getType());
        auto isArray = isNamedTuple || (!fields.empty() && llvm::all_of(fields, [](auto &fieldInfo) { return !fieldInfo.id; }));
        if (!inspect && !isArray)
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("[object Object]")));
        }

        SmallVector<std::pair<mlir::Attribute, mlir::Value>> fieldValues;
        for (auto [index, fieldInfo] : enumerate(fields))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! processing #" << index << " field [" << fieldInfo.id << "]\n";);

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, builder.getI32IntegerAttr(index));
            auto fieldValue = cl.Tuple(tupleType, true);
            VALIDATE(value, location)
            fieldValues.push_back({isNamedTuple ? mlir::Attribute() : fieldInfo.id, fieldValue});
        }

        if (inspect)
        {
            return fieldsToString(location, fieldValues, genContext);
        }

        // `1,a`: an element that is null or undefined is "" (Array.prototype.join)
        SmallVector<mlir::Value> strs;
        auto commaValue = builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(","));
        for (auto [index, field] : enumerate(fieldValues))
        {
            if (index > 0)
            {
                strs.push_back(commaValue);
            }

            auto fieldValue = field.second;
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(fieldValue.getType()))
            {
                continue;
            }

            if (!isa<mlir_ts::StringType>(fieldValue.getType()))
            {
                CAST(fieldValue, location, stringType, fieldValue, genContext);
            }

            strs.push_back(fieldValue);
        }

        return concatStrings(location, strs);
    }

    // A key as console.log prints it: a name as it is, any other in quotes (Node's keyStrRegExp: a `$` is no letter)
    static std::string inspectedKey(StringRef name)
    {
        auto isLetter = [](char c) { return llvm::isAlpha(c) || c == '_'; };
        if (!name.empty() && isLetter(name.front()) && llvm::all_of(name, [&](char c) { return isLetter(c) || llvm::isDigit(c); }))
        {
            return name.str();
        }

        auto quote = name.contains('\'') ? (!name.contains('"') ? '"' : !name.contains('`') && !name.contains("${") ? '`' : '\'') : '\'';
        std::string text(1, quote);
        for (auto c : name)
        {
            switch (c)
            {
            case '\n': text += "\\n"; break;
            case '\r': text += "\\r"; break;
            case '\t': text += "\\t"; break;
            case '\b': text += "\\b"; break;
            case '\f': text += "\\f"; break;
            case '\\': text += "\\\\"; break;
            default:
                if (c == quote && quote == '\'')
                {
                    text += "\\'";
                }
                else if (static_cast<unsigned char>(c) < 32 || c == 127)
                {
                    text += "\\x" + llvm::toHex(StringRef(&c, 1));
                }
                else
                {
                    text += c;
                }
            }
        }

        return text + quote;
    }

    // console.log's form of fields: `{ a: 1, b: 'text' }`, a string's in quotes, a function's
    // `[Function: name]`; `[ 1, 'a' ]` when none has a name (a tuple); `{}` and `[]` when there are none.
    // With the marks INSPECT_LAYOUT_SOURCE reads. A field that may be missing (`a?: T`, isDeclaredOptionalField) is left out then
    // (#2147), as `in`, Object.keys and JSON.stringify leave it
    ValueOrLogicalResult MLIRGenImpl::fieldsToString(mlir::Location location,
        ::llvm::ArrayRef<std::pair<mlir::Attribute, mlir::Value>> fieldValues, const GenContext &genContext)
    {
        auto stringType = getStringType();
        if (fieldValues.empty())
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("{}")));
        }

        auto isArray = llvm::all_of(fieldValues, [](auto &field) { return !field.first; });

        // a generator's object, whose fields are how it runs (#2184)
        if (llvm::any_of(fieldValues, [](auto &field) {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.first);
                return name && name.getValue() == GENERATOR_STEP;
            }))
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("Object [Generator] {}")));
        }

        auto text = [&](StringRef s) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(s));
        };

        // `get_b` and `set_b` are the accessors of b: `b: [Getter/Setter]` (#2188)
        auto hasField = [&](StringRef name) {
            return llvm::any_of(fieldValues, [&](auto &field) {
                auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(field.first);
                return nameAttr && nameAttr.getValue() == name && mth.isAnyFunctionType(field.second.getType());
            });
        };

        // the fields keyed by a symbol come last, `Symbol(d): 1` (#2239)
        auto isSymbolField = [](const std::pair<mlir::Attribute, mlir::Value> &field) {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.first);
            return name && isSymbolFieldName(name.getValue());
        };
        // ...and those keyed by an array index first, in their order: `{ b: 1, 2: "x", 1: "y" }` is `{ '1': 'y', '2': 'x', b: 1 }`
        auto indexOf = [](const std::pair<mlir::Attribute, mlir::Value> &field) -> std::optional<uint32_t> {
            if (auto integerAttr = dyn_cast_or_null<mlir::IntegerAttr>(field.first))
            {
                auto index = integerAttr.getValue();
                return !index.isNegative() && index.getActiveBits() <= 32 ? std::optional<uint32_t>((uint32_t)index.getZExtValue()) : std::nullopt;
            }

            uint32_t index = 0;
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.first);
            return name && !name.getValue().getAsInteger(10, index) && std::to_string(index) == name.getValue().str()
                ? std::optional<uint32_t>(index) : std::nullopt;
        };
        SmallVector<std::pair<mlir::Attribute, mlir::Value>> orderedFields;
        llvm::copy_if(fieldValues, std::back_inserter(orderedFields), [&](auto &field) { return (bool)indexOf(field); });
        llvm::stable_sort(orderedFields, [&](auto &left, auto &right) { return *indexOf(left) < *indexOf(right); });
        llvm::copy_if(fieldValues, std::back_inserter(orderedFields), [&](auto &field) { return !isSymbolField(field) && !indexOf(field); });
        llvm::copy_if(fieldValues, std::back_inserter(orderedFields), isSymbolField);

        SmallVector<mlir::Value> strs;
        strs.push_back(text(isArray ? "\x01" "Array\x02[" : "\x01" "Object\x02{"));
        for (auto &field : orderedFields)
        {
            auto fieldId = field.first;
            auto fieldValue = field.second;

            auto accessor = dyn_cast_or_null<mlir::StringAttr>(fieldId);
            auto accessorName = accessor && mth.isAnyFunctionType(fieldValue.getType()) ? accessor.getValue() : StringRef();
            if (accessorName.size() > 4 && (accessorName.starts_with("get_") || accessorName.starts_with("set_")))
            {
                auto isGetter = accessorName.starts_with("get_");
                auto key = accessorName.substr(4);
                auto isPair = hasField(((isGetter ? "set_" : "get_") + key).str());
                if (isGetter || !isPair)
                {
                    strs.push_back(text("\x02" + inspectedKey(key.str()) + ": "
                                        + (isPair ? "[Getter/Setter]" : isGetter ? "[Getter]" : "[Setter]")));
                }

                continue;
            }

            std::string fieldName;
            if (auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(fieldId))
            {
                fieldName = nameAttr.getValue().str();
            }
            // (`{ 2: 3 }`, `{ 1.5: "x" }`: the number as text, without its type, #2169)
            else if (auto integerAttr = dyn_cast_or_null<mlir::IntegerAttr>(fieldId))
            {
                llvm::SmallString<16> digits;
                integerAttr.getValue().toStringSigned(digits);
                fieldName = digits.str().str();
            }
            else if (auto floatAttr = dyn_cast_or_null<mlir::FloatAttr>(fieldId))
            {
                llvm::SmallString<32> digits;
                floatAttr.getValue().toString(digits, 0, 21);
                fieldName = digits.str().str();
            }
            else if (fieldId)
            {
                llvm::raw_string_ostream os(fieldName);
                fieldId.print(os);
            }

            auto fieldKey = isSymbolField(field) ? fieldName.substr(0, fieldName.rfind(")@") + 1) : inspectedKey(fieldName);
            auto start = std::string("\x02") + (fieldId ? fieldKey + ": " : "");
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(fieldValue.getType());
            auto isOptionalFunction = optionalType && mth.isAnyFunctionType(optionalType.getElementType());
            if (optionalType && (isOptionalFunction || isDeclaredOptionalField(fieldId, optionalType)))
            {
                auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), fieldValue);
                auto present = conditionalValue(location, hasValue,
                    [&]() -> ValueOrLogicalResult {
                        // (`b?: () => number` that is not there was printed as a method, `{ b: [Function: b] }`)
                        if (isOptionalFunction)
                        {
                            return text(start + (fieldName.empty() ? "[Function (anonymous)]" : "[Function: " + fieldName + "]"));
                        }

                        auto presentValue = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), fieldValue);
                        auto inspected = mlirGenInspectMarked(location, presentValue, true, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(inspected)
                        return concatStrings(location, {text(start), V(inspected)});
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult { return text(""); });
                EXIT_IF_FAILED_OR_NO_VALUE(present)
                strs.push_back(V(present));
                continue;
            }

            strs.push_back(text(start));

            // what a generator's `next()` gives when it is done, `{ value: undefined, done: true }`: its `value` is typed as
            // what the generator yields, and holds nothing - a null pointer, read as an object (#2297)
            auto isDoneField = [](const std::pair<mlir::Attribute, mlir::Value> &other) {
                auto name = dyn_cast_or_null<mlir::StringAttr>(other.first);
                return name && name.getValue() == "done" && isa<mlir_ts::BooleanType>(other.second.getType());
            };
            if (fieldName == "value" && fieldValues.size() == 2 && llvm::any_of(fieldValues, isDoneField)
                && isa<mlir_ts::ObjectType, mlir_ts::ClassType, mlir_ts::ArrayType, mlir_ts::StringType>(fieldValue.getType()))
            {
                CAST_A(address, location, getOpaqueType(), fieldValue, genContext);
                auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                auto isThere = builder.create<mlir_ts::LogicalBinaryOp>(
                    location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::ExclamationEqualsEqualsToken), address, nullValue);
                auto inspected = conditionalValue(location, isThere,
                    [&]() -> ValueOrLogicalResult { return mlirGenInspectMarked(location, fieldValue, true, genContext); },
                    [&](mlir::Type) -> ValueOrLogicalResult { return text("undefined"); });
                EXIT_IF_FAILED_OR_NO_VALUE(inspected)
                strs.push_back(V(inspected));
                continue;
            }

            if (mth.isAnyFunctionType(fieldValue.getType()))
            {
                strs.push_back(text(fieldName.empty() ? "[Function (anonymous)]" : "[Function: " + fieldName + "]"));
                continue;
            }

            auto inspected = mlirGenInspectMarked(location, fieldValue, true, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(inspected)
            strs.push_back(V(inspected));
        }

        strs.push_back(text("\x03"));
        return concatStrings(location, strs);
    }

    // A helper made from source once per module (parsePartialStatements: `__x` is `.x`): its reference, made first
    // when the module has none yet
    mlir::Value MLIRGenImpl::ensureSourceHelper(mlir::Location location, StringRef helperName, StringRef source,
        const GenContext &genContext)
    {
        auto funcName = ("." + helperName).str();
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(source.str()))))
            {
                return mlir::Value();
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
        }

        return funcRef;
    }

    // A helper made from source once per module, called with the values
    ValueOrLogicalResult MLIRGenImpl::callInspectHelper(mlir::Location location, StringRef helperName, StringRef source,
        ArrayRef<mlir::Value> values, const GenContext &genContext)
    {
        auto funcRef = ensureSourceHelper(location, helperName, source, genContext);
        if (!funcRef)
        {
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> operands(values.begin(), values.end());
        GenContext helperGenContext(genContext);
        helperGenContext.inspectArguments = false;
        return mlirGenCallExpression(location, funcRef, {}, operands, helperGenContext);
    }

    // An `any` made a string, by what it holds (its `typeof`), as String() makes it (`inspect` false: an array's
    // elements joined by ",", null and undefined ones as "", an object "[object Object]" or its toString's) or as
    // console.log prints it (`[ 1, 'a' ]`, `{ a: 1 }`; `nested`: inside an array or an object, a string in
    // quotes). Every `any` made a string is made so here (castToStringSpecialCases): the unboxing to string
    // threw "Can't cast from any type" for an object, an array or a function (`String(a)` of an `any[]` holding
    // objects, `console.log(e)` of a caught error). It does not call that unboxing either: made from in here while
    // it was itself being made, it was made twice ("redefinition of symbol named '.unbox<!ts.string>'"). What a
    // `typeof` narrows `a` to is made a string instead.
    // Its names are written `__x` (`.x`, as a helper's are): made from inside a function (`__Array.join` of the
    // default library), a plain name (`i`) was resolved to that function's own, and the helper was made a closure of
    // it, taking it as a hidden argument ("Expected 4 arguments, but got 3").
    static const char *ANY_STRING_HELPER_SOURCE =
        "function __any_string<TAnyString>(__value: any, __show: boolean, __nested: boolean): string {\n"
        "    const __box = __value;\n"
        "    if (typeof __value == 'string') return __show && __nested ? __inspect(__value) : __value;\n"
        "    if (typeof __value == 'undefined') return 'undefined';\n"
        "    if (typeof __value == 'null') return 'null';\n"
        "    if (typeof __value == 'number') return \"\" + __value;\n"
        "    if (typeof __value == 'boolean') return \"\" + __value;\n"
        "    if (typeof __value == 'bigint') return __show ? __value + \"n\" : \"\" + __value;\n"
        "    if (typeof __value == 'char') return \"\" + __value;\n"
        "    if (typeof __value == 'f32') return \"\" + __value;\n"
        "    if (typeof __value == 'f64') return \"\" + __value;\n"
        "    if (typeof __value == 'index') return \"\" + __value;\n"
        "    if (typeof __value == 'i8') return \"\" + __value;\n"
        "    if (typeof __value == 's8') return \"\" + __value;\n"
        "    if (typeof __value == 'u8') return \"\" + __value;\n"
        "    if (typeof __value == 'i16') return \"\" + __value;\n"
        "    if (typeof __value == 's16') return \"\" + __value;\n"
        "    if (typeof __value == 'u16') return \"\" + __value;\n"
        "    if (typeof __value == 'i32') return \"\" + __value;\n"
        "    if (typeof __value == 's32') return \"\" + __value;\n"
        "    if (typeof __value == 'u32') return \"\" + __value;\n"
        "    if (typeof __value == 'i64') return \"\" + __value;\n"
        "    if (typeof __value == 's64') return \"\" + __value;\n"
        "    if (typeof __value == 'u64') return \"\" + __value;\n"
        // An array, a tuple or an object, walked by its keys (an array's by for-in too: its `length` read here was
        // taken for a local of the function the helper was first made in, `__Array.join`'s, as a capture). A tuple
        // whose keys are 0, 1, ... is an array literal of mixed elements (`[{ v: 1 }, "s"]`).
        // (and a dictionary, what JSON.parse makes: its keys adapter has a key no program's has, #2232)
        "    const __kind = typeof __value;\n"
        "    let __isObject = __kind == 'array' || __kind == 'tuple' || __kind == 'object';\n"
        "    if (__kind == 'class' && \".dictionary\" in __box) __isObject = true;\n"
        "    if (__isObject) {\n"
        "        let __count = 0;\n"
        "        let __isArray = __kind == 'array' || __kind == 'tuple';\n"
        "        for (const __k in __box) { if (__k != \"\" + __count) __isArray = false; __count++; }\n"
        "        if (!__show && !__isArray) return \"[object Object]\";\n"
        "        let __s = __show ? (__isArray ? \"\\x01Array\\x02[\" : \"\\x01Object\\x02{\") : \"\";\n"
        "        let __seen = 0;\n"
        "        for (const __k in __box) {\n"
        // (an array is read by its index: by the key's text it read undefined)
        "            const __v = __kind == 'array' ? __box[__seen] : __box[__k];\n"
        "            if (__show) __s += \"\\x02\"; else if (__seen > 0) __s += \",\";\n"
        "            __seen++;\n"
        "            if (__isArray) {\n"
        "                if (__show || !(typeof __v == 'undefined' || typeof __v == 'null')) __s += __any_string(__v, __show, true);\n"
        "                continue;\n"
        "            }\n"
        "            __s += __inspect_key(__k) + \": \" + (typeof __v == 'function' ? \"[Function: \" + __k + \"]\" : __any_string(__v, true, true));\n"
        "        }\n"
        "        return __show ? __s + \"\\x03\" : __s;\n"
        "    }\n"
        "    if (typeof __value == 'class' || typeof __value == 'interface') {\n"
        "        if (\"toString\" in __box) { const __text = __box.toString(); if (typeof __text == 'string') return __text; }\n"
        "        return \"[object Object]\";\n"
        "    }\n"
        "    if (typeof __value == 'function') return __show ? \"[Function (anonymous)]\" : \"function\";\n"
        "    return \"[object Object]\";\n"
        "}\n";

    // The helper under -mm=own (#2039), which reads no `any` by key (mlirGenAnyKey): what it holds by its `typeof`, an
    // Error (`catch (e: any)`) by its toString, any other object "[object Object]". The unboxing it used before threw
    // "Can't cast from any type" for every object. (Its Error line is put in only where there is an Error class: not
    // under --no-default-lib.)
    static const char *ANY_STRING_OWN_HELPER_SOURCE =
        "function __any_string_own<TAnyString>(__value: any, __show: boolean, __nested: boolean): string {\n"
        "    if (typeof __value == 'string') return __show && __nested ? \"'\" + __value + \"'\" : __value;\n"
        "    if (typeof __value == 'undefined') return 'undefined';\n"
        "    if (typeof __value == 'null') return 'null';\n"
        "    if (typeof __value == 'number') return \"\" + __value;\n"
        "    if (typeof __value == 'boolean') return \"\" + __value;\n"
        "    if (typeof __value == 'bigint') return \"\" + __value;\n"
        "    if (typeof __value == 'char') return \"\" + __value;\n"
        "    if (typeof __value == 'f32') return \"\" + __value;\n"
        "    if (typeof __value == 'f64') return \"\" + __value;\n"
        "    if (typeof __value == 'index') return \"\" + __value;\n"
        "    if (typeof __value == 'i8') return \"\" + __value;\n"
        "    if (typeof __value == 's8') return \"\" + __value;\n"
        "    if (typeof __value == 'u8') return \"\" + __value;\n"
        "    if (typeof __value == 'i16') return \"\" + __value;\n"
        "    if (typeof __value == 's16') return \"\" + __value;\n"
        "    if (typeof __value == 'u16') return \"\" + __value;\n"
        "    if (typeof __value == 'i32') return \"\" + __value;\n"
        "    if (typeof __value == 's32') return \"\" + __value;\n"
        "    if (typeof __value == 'u32') return \"\" + __value;\n"
        "    if (typeof __value == 'i64') return \"\" + __value;\n"
        "    if (typeof __value == 's64') return \"\" + __value;\n"
        "    if (typeof __value == 'u64') return \"\" + __value;\n"
        "@ERROR@"
        "    if (typeof __value == 'function') return __show ? \"[Function (anonymous)]\" : \"function\";\n"
        "    return \"[object Object]\";\n"
        "}\n";

    ValueOrLogicalResult MLIRGenImpl::callAnyStringHelper(mlir::Location location, mlir::Value value, bool inspect,
        bool nested, const GenContext &genContext)
    {
        auto boolValue = [&](bool flag) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(flag));
        };

        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            auto withError = getClassInfoByFullName("Error") != nullptr;
            std::string source(ANY_STRING_OWN_HELPER_SOURCE);
            auto at = source.find("@ERROR@");
            // (its name and message, as Error.prototype.toString makes them: a call of a method of the unboxed Error took the
            // parameter for an owner, and a caller's borrowed value - a for...of element of a global iterator - was released)
            source.replace(at, 7, withError ? "    if (__value instanceof Error) { const __error = <Error>__value; "
                                              "return __error.message == undefined || __error.message == '' ? __error.name : __error.name + ': ' + __error.message; }\n"
                                            : "");
            if (!withError)
            {
                auto name = source.find("__any_string_own");
                source.replace(name, 16, "__any_string_own_no_error");
            }

            return callInspectHelper(location, withError ? "any_string_own" : "any_string_own_no_error", source,
                                     {value, boolValue(inspect), boolValue(nested)}, genContext);
        }

        return callInspectHelper(location, "any_string", ANY_STRING_HELPER_SOURCE,
                                 {value, boolValue(inspect), boolValue(nested)}, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenMatchAsArray(mlir::Location location, mlir::Value value, const GenContext &genContext, bool textsOnly)
    {
        // a group that took no part in the match is undefined (USER RULING, #2125)
        if (!textsOnly)
        {
            if (isMatchObject(value.getType()))
            {
                return callInspectHelper(location, "match_as_groups",
                    "function __match_as_groups<TMatch>(__m: TMatch): (string | undefined)[] {\n"
                    "    const __r: (string | undefined)[] = [];\n"
                    "    for (let __i = 0; __i < __m.length; __i++) __r.push(__m.get(__i));\n"
                    "    return __r;\n"
                    "}\n", {value}, genContext);
            }

            return callInspectHelper(location, "match_or_null_as_groups",
                "function __match_or_null_as_groups<TMatch>(__m: TMatch): (string | undefined)[] | null {\n"
                "    if (__m === null) return null;\n"
                "    const __r: (string | undefined)[] = [];\n"
                "    for (let __i = 0; __i < __m.length; __i++) __r.push(__m.get(__i));\n"
                "    return __r;\n"
                "}\n", {value}, genContext);
        }

        // ...and "" in a `string[]`, which holds no undefined
        if (isMatchObject(value.getType()))
        {
            return callInspectHelper(location, "match_as_array",
                "function __match_as_array<TMatch>(__m: TMatch): string[] {\n"
                "    const __r: string[] = [];\n"
                "    for (let __i = 0; __i < __m.length; __i++) __r.push(__m.get(__i) ?? \"\");\n"
                "    return __r;\n"
                "}\n", {value}, genContext);
        }

        return callInspectHelper(location, "match_or_null_as_array",
            "function __match_or_null_as_array<TMatch>(__m: TMatch): string[] | null {\n"
            "    if (__m === null) return null;\n"
            "    const __r: string[] = [];\n"
            "    for (let __i = 0; __i < __m.length; __i++) __r.push(__m.get(__i) ?? \"\");\n"
            "    return __r;\n"
            "}\n", {value}, genContext);
    }

    // `structuredClone(x)` (#1718): a copy of x and of all it holds, made by its type. Unlike JavaScript's it does not know
    // an object met twice (it is copied twice), so one that holds itself is copied without an end. A class's object, which
    // JavaScript makes a plain object of its fields, a function and an `any` are refused. Of an interface's value, the
    // fields the interface has are copied.
    ValueOrLogicalResult MLIRGenImpl::mlirGenStructuredClone(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        auto wideType = mth.wideStorageType(value.getType());
        if (wideType != value.getType())
        {
            CAST(value, location, wideType, value, genContext);
        }

        auto type = value.getType();
        auto notSupported = [&](StringRef what) -> ValueOrLogicalResult {
            emitError(location) << TSLANG_CODE(20329) << "structuredClone of " << what << " is not supported (" << to_print(type) << ")";
            return mlir::failure();
        };

        if (isa<mlir_ts::StringType>(type) && compileOptions.memoryModel == MemoryModelOwn)
        {
            // a text of its own: the copy's owner is not the value's
            return callInspectHelper(location, "structured_clone_string",
                "function __structured_clone_string<TCloned>(__s: TCloned): string { return \"\" + __s; }\n", {value}, genContext);
        }

        if (isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::CharType, mlir_ts::BigIntType, mlir_ts::NullType,
                mlir_ts::UndefinedType, mlir_ts::EnumType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type))
        {
            return V(value);
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
            return conditionalValue(location, hasValue,
                [&]() -> ValueOrLogicalResult {
                    auto present = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), value);
                    auto cloned = mlirGenStructuredClone(location, present, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(cloned)
                    return cast(location, type, V(cloned), genContext);
                },
                [&](mlir::Type) -> ValueOrLogicalResult {
                    return V(builder.create<mlir_ts::OptionalUndefOp>(location, type));
                });
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            if (isUnionToldApartByTag(location, unionType, true))
            {
                return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) {
                    return mlirGenStructuredClone(location, memberValue, genContext);
                }, genContext);
            }

            // `T | null`, one pointer with no tag
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType) && baseType && baseType != type)
            {
                auto isNullish = mlirGenIsNullish(location, value, genContext);
                if (!isNullish)
                {
                    return mlir::failure();
                }

                return conditionalValue(location, isNullish,
                    [&]() -> ValueOrLogicalResult {
                        return cast(location, type, builder.create<mlir_ts::NullOp>(location, getNullType()), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        auto present = builder.create<mlir_ts::CastOp>(location, baseType, value);
                        auto cloned = mlirGenStructuredClone(location, present, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(cloned)
                        return cast(location, type, V(cloned), genContext);
                    });
            }

            return notSupported("a value of this union type");
        }

        if (isa<mlir_ts::ArrayType>(type))
        {
            return callInspectHelper(location, "structured_clone_array",
                "function __structured_clone_array<TCloned>(__a: TCloned[]): TCloned[] {\n"
                "    const __r: TCloned[] = [];\n"
                "    for (let __i = 0; __i < __a.length; __i++) __r.push(__structured_clone(__a[__i]));\n"
                "    return __r;\n"
                "}\n", {value}, genContext);
        }

        if (dictionaryClassInfoOf(type, genContext))
        {
            return callInspectHelper(location, "structured_clone_dictionary",
                "function __structured_clone_dictionary<TCloned>(__d: TCloned): TCloned {\n"
                "    const __r: TCloned = {};\n"
                "    for (const __k in __d) __r[__k] = __structured_clone(__d[__k]);\n"
                "    return __r;\n"
                "}\n", {value}, genContext);
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto name = classType.getName().getValue();
            if (name == "Date")
            {
                return callInspectHelper(location, "structured_clone_date",
                    "function __structured_clone_date<TCloned>(__d: TCloned): TCloned { return new Date(__d.getTime()); }\n", {value}, genContext);
            }

            if (name.starts_with("Map<") && getGenericClassInfoByFullName("Map"))
            {
                return callInspectHelper(location, "structured_clone_map",
                    "function __structured_clone_map<TKey, TCloned>(__m: Map<TKey, TCloned>): Map<TKey, TCloned> {\n"
                    "    const __r = new Map<TKey, TCloned>();\n"
                    "    for (const [__k, __v] of __m) __r.set(__structured_clone(__k), __structured_clone(__v));\n"
                    "    return __r;\n"
                    "}\n", {value}, genContext);
            }

            if (name.starts_with("Set<") && getGenericClassInfoByFullName("Set"))
            {
                return callInspectHelper(location, "structured_clone_set",
                    "function __structured_clone_set<TCloned>(__s: Set<TCloned>): Set<TCloned> {\n"
                    "    const __r = new Set<TCloned>();\n"
                    "    for (const __v of __s) __r.add(__structured_clone(__v));\n"
                    "    return __r;\n"
                    "}\n", {value}, genContext);
            }

            return notSupported("an object of a class");
        }

        auto quotedName = [](StringRef name) {
            std::string quoted = "\"";
            for (auto c : name)
            {
                if (c == '"' || c == '\\')
                {
                    quoted += '\\';
                }

                quoted += c;
            }

            return quoted + "\"";
        };
        auto callOwnHelper = [&](const std::string &copied) {
            auto helperName = "structured_clone_" + std::to_string(MLIRHelper::hashOfType(type));
            return callInspectHelper(location, helperName,
                "function __" + helperName + "<TCloned>(__o: TCloned): TCloned { return " + copied + "; }\n", {value}, genContext);
        };

        if (isa<mlir_ts::InterfaceType>(type))
        {
            SmallVector<std::string> names;
            SmallVector<std::string> methods;
            if (!anyKeysOfType(type, names, methods) || names.empty() || !methods.empty())
            {
                return notSupported("a value of an interface with methods, or with no fields,");
            }

            std::string fields;
            for (auto &name : names)
            {
                fields += (fields.empty() ? "" : ", ") + quotedName(name) + ": __structured_clone(__o[" + quotedName(name) + "])";
            }

            return callOwnHelper("{ " + fields + " }");
        }

        // an object's fields, or a tuple's elements: a helper of the type's own
        auto storageType = type;
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            storageType = objectType.getStorageType();
        }

        // (a type that holds itself, `type Tree = { kids: Tree[] }`, has its fields by name)
        if (auto objectStorageType = dyn_cast<mlir_ts::ObjectStorageType>(storageType))
        {
            storageType = mlir_ts::TupleType::get(builder.getContext(), objectStorageType.getFields());
        }

        auto tupleType = dyn_cast<mlir_ts::TupleType>(storageType);
        if (!tupleType || tupleType.size() == 0)
        {
            return notSupported("a value of this type");
        }

        auto isList = isTupleOfElements(tupleType);
        std::string fields;
        for (auto [index, field] : llvm::enumerate(tupleType.getFields()))
        {
            if (mth.isAnyFunctionType(mth.stripOptionalType(field.type)))
            {
                return notSupported("an object with a function in it");
            }

            fields += index ? ", " : "";
            if (isList)
            {
                fields += "__structured_clone(__o[" + std::to_string(index) + "])";
                continue;
            }

            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            if (!name)
            {
                return notSupported("an object with a key that is no name");
            }

            auto quoted = quotedName(name.getValue());
            fields += quoted + ": __structured_clone(__o[" + quoted + "])";
        }

        return callOwnHelper(isList ? "[" + fields + "]" : "{ " + fields + " }");
    }

    // The text of a value with its arrays and objects marked (mlirGenInspectMarked) laid out as Node's util.inspect lays it
    // out (#2145, #2146): what is inside three others is `[Array]` or `[Object]`, one of up to 72 characters is on a line, a
    // longer one has a line for each element, and an array of more than six elements is in columns. The marks:
    //   \x01 name \x02 opening (\x02 element)* \x03
    // name is what it is called when it is too deep; the opening ends in the bracket or the brace. \x04 starts a string with
    // line breaks in it, and \x05 and its quote are at each: a long one is a line for each of its lines.
    // Written with what a program has without the default library: a string's length and its characters.
    // A character is read as its code and text is put together in a buffer, each string made once: text made longer by one
    // character at a time took most of the time of a console.log of an object (#2405).
    static const char *INSPECT_LAYOUT_SOURCE = R"TS(
function __inspect_width<TWidth>(__t: TWidth, __wide: boolean): number {
    const __n: number = __t.length;
    let __w: number = 0;
    for (let __i: number = 0; __i < __n; __i++) {
        const __b = <int>__t[__i] & 255;
        if (__b >= 128 && __b < 192) continue;
        __w += __b >= 240 || (__wide && __b >= 227) ? 2 : 1;
    }
    return __w;
}
function __inspect_put<TPut>(__b: char[], __t: TPut): void {
    const __n: number = __t.length;
    for (let __i: number = 0; __i < __n; __i++) __b.push(__t[__i]);
}
function __inspect_line<TLine>(__b: char[], __indent: TLine): void {
    __b.push(<char>10);
    for (let __i: number = 0; __i < __indent; __i++) __b.push(<char>32);
}
function __inspect_columns<TColumns>(__widths: TColumns[], __count: number, __all: number, __indent: number): number {
    let __total: number = 0;
    let __max: number = 0;
    for (let __i: number = 0; __i < __count; __i++) {
        __total += __widths[__i] + 2;
        if (__widths[__i] > __max) __max = __widths[__i];
    }
    const __actual = __max + 2;
    if (!(__actual * 3 + __indent < 80 && (__total / __actual > 5 || __max <= 6))) return 1;
    const __square = __actual - __total / __all;
    let __bias: number = __square > 1 ? __square : 1;
    for (let __i: number = 0; __i < 40; __i++) __bias = (__bias + __square / __bias) / 2;
    if (__square <= 0) __bias = 0;
    let __biased: number = __actual - 3 - __bias;
    if (__biased < 1) __biased = 1;
    let __columns: number = 1;
    while (__columns < 12 && (__columns + 0.5) * (__columns + 0.5) * __biased <= 2.5 * __count) __columns++;
    while (__columns > 1 && __columns * __actual > 80 - __indent) __columns--;
    return __columns;
}
function __inspect_range<TRange>(__t: TRange, __from: number, __to: number, __level: number, __indent: number): string {
    const __out: char[] = [];
    let __i: number = __from;
    while (__i < __to) {
        const __c = <int>__t[__i] & 255;
        if (__c == 4) {
            let __raw: number = 0;
            let __j: number = __i + 2;
            while (__j < __to) {
                const __d = <int>__t[__j] & 255;
                if (__d == 4) break;
                if (__d == 5) { __j += 2; continue; }
                if (__d == 92) __j += (<int>__t[__j + 1] & 255) == 120 ? 3 : 1;
                __raw++;
                __j++;
            }
            const __lines = __raw - 1 > 16 && __raw - 1 > 76 - __indent;
            __i++;
            while (__i < __to) {
                const __d = <int>__t[__i] & 255;
                if (__d == 4) break;
                if (__d == 5) {
                    if (__lines) {
                        __out.push(__t[__i + 1]);
                        __inspect_put(__out, " +");
                        __inspect_line(__out, __indent + 2);
                        __out.push(__t[__i + 1]);
                    }
                    __i += 2;
                    continue;
                }
                __out.push(__t[__i]);
                __i++;
            }
            __i++;
            continue;
        }
        if (__c != 1) {
            __out.push(__t[__i]);
            __i++;
            continue;
        }
        __i++;
        const __name = __i;
        while (__i < __to && (<int>__t[__i] & 255) != 2) __i++;
        const __nameEnd = __i;
        __i++;
        const __open = __i;
        while (__i < __to && (<int>__t[__i] & 255) != 2 && (<int>__t[__i] & 255) != 3) __i++;
        const __openEnd = __i;
        const __isList = __openEnd > __open && (<int>__t[__openEnd - 1] & 255) == 91;
        const __items: string[] = [];
        while (__i < __to && (<int>__t[__i] & 255) == 2) {
            __i++;
            const __start = __i;
            let __depth: number = 0;
            while (__i < __to) {
                const __d = <int>__t[__i] & 255;
                if (__depth == 0 && (__d == 2 || __d == 3)) break;
                if (__d == 1) __depth++;
                if (__d == 3) __depth--;
                __i++;
            }
            __items.push(__level > 2 ? "" : __inspect_range(__t, __start, __i, __level + 1, __indent + 2));
        }
        __i++;
        const __all: number = __items.length;
        if (__all > 0 && __level > 2) {
            __out.push(<char>91);
            for (let __k: number = __name; __k < __nameEnd; __k++) __out.push(__t[__k]);
            __out.push(<char>93);
            continue;
        }
        for (let __k: number = __open; __k < __openEnd; __k++) __out.push(__t[__k]);
        if (__all == 0) {
            __out.push(__isList ? <char>93 : <char>125);
            continue;
        }
        const __widths: number[] = [];
        let __numbers = true;
        let __broken = false;
        let __length: number = __all + __all + __indent + (__openEnd - __open) + 10;
        for (let __k: number = 0; __k < __all; __k++) {
            const __item = __items[__k];
            const __size: number = __item.length;
            __widths.push(__inspect_width(__item, true));
            __length += __inspect_width(__item, false);
            for (let __m: number = 0; __m < __size; __m++) if ((<int>__item[__m] & 255) == 10) __broken = true;
            const __first = <int>__item[0] & 255;
            if (__k < 100 && !((__first >= 48 && __first <= 57) || __first == 45 || __item == "NaN" || __item == "Infinity")) __numbers = false;
        }
        const __count = __all > 100 ? 100 : __all;
        const __columns = __isList && __all > 6 ? __inspect_columns(__widths, __count, __all, __indent) : 1;
        if (__columns == 1) {
            const __one = !__broken && __length <= 80;
            for (let __k: number = 0; __k < __all; __k++) {
                if (__k > 0) __out.push(<char>44);
                if (__one) __out.push(<char>32); else __inspect_line(__out, __indent + 2);
                __inspect_put(__out, __items[__k]);
            }
            if (__one) __out.push(<char>32); else __inspect_line(__out, __indent);
            __out.push(__isList ? <char>93 : <char>125);
            continue;
        }
        const __wide: number[] = [];
        for (let __k: number = 0; __k < __columns; __k++) {
            let __max: number = 0;
            for (let __m: number = __k; __m < __count; __m += __columns) if (__widths[__m] > __max) __max = __widths[__m];
            __wide.push(__max);
        }
        for (let __k: number = 0; __k < __count; __k++) {
            const __column = __k % __columns;
            if (__column == 0) {
                if (__k > 0) __out.push(<char>44);
                __inspect_line(__out, __indent + 2);
            }
            const __pad = __wide[__column] - __widths[__k];
            const __last = __column == __columns - 1 || __k == __count - 1;
            if (__numbers) for (let __m: number = 0; __m < __pad; __m++) __out.push(<char>32);
            __inspect_put(__out, __items[__k]);
            if (__last) continue;
            __out.push(<char>44);
            __out.push(<char>32);
            if (!__numbers) for (let __m: number = 0; __m < __pad; __m++) __out.push(<char>32);
        }
        if (__count < __all) {
            __out.push(<char>44);
            __inspect_line(__out, __indent + 2);
            __inspect_put(__out, __items[__count]);
        }
        __inspect_line(__out, __indent);
        __out.push(__isList ? <char>93 : <char>125);
    }
    __out.push(<char>0);
    return <string><Opaque>Ref(__out[0]) + "";
}
function __inspect_layout<TLayout>(__t: TLayout, __level: number, __indent: number): string {
    return __inspect_range(__t, 0, __t.length, __level, __indent);
}
)TS";

    // The names of the fields `console.table` has columns for: of an object, an interface, and a class's public ones, its base's
    // first. `optionals`: those that may be left out. False for a type without
    bool MLIRGenImpl::tableFieldsOf(mlir::Type type, SmallVector<std::string> &names, llvm::StringSet<> &optionals)
    {
        SmallVector<std::string> methods;
        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(type))
        {
            return anyKeysOfType(type, names, methods, &optionals) && !names.empty();
        }

        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        if (!classInfo || defaultLibClassNames.contains(classType.getName().getValue().split('<').first))
        {
            return false;
        }

        std::function<void(ClassInfo::TypePtr)> walk = [&](ClassInfo::TypePtr info) {
            for (auto &baseClass : info->baseClasses)
            {
                walk(baseClass);
            }

            auto storageType = mlir::cast<mlir_ts::ClassStorageType>(info->classType.getStorageType());
            for (auto &field : storageType.getFields())
            {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!name || field.accessLevel != mlir_ts::AccessLevel::Public || name.getValue().starts_with(".")
                    || name.getValue().starts_with("#") || llvm::is_contained(names, name.getValue())
                    || llvm::any_of(info->baseClasses, [&](auto &base) { return base->fullName == name.getValue(); }))
                {
                    continue;
                }

                names.push_back(name.getValue().str());
                if (field.isConditional || isa<mlir_ts::OptionalType>(field.type))
                {
                    optionals.insert(name.getValue());
                }
            }
        };

        walk(classInfo);
        return !names.empty();
    }

    // a name as a string of a helper's source
    static std::string quotedName(StringRef name)
    {
        std::string quoted = "\"";
        for (auto c : name)
        {
            quoted += c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
        }

        return quoted + "\"";
    }

    // A value as a cell of `console.table` has it: laid out by itself, an object in it `[Object]`, itself too when it has more than
    // two fields
    ValueOrLogicalResult MLIRGenImpl::mlirGenTableCell(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        auto type = value.getType();
        auto marked = mlirGenInspectMarked(location, value, true, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(marked)
        if (!isInspectedWithMarks(type, genContext) && !isa<mlir_ts::StringType, mlir_ts::CharType>(mth.stripLiteralType(type)))
        {
            return marked;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            type = optionalType.getElementType();
        }

        SmallVector<std::string> names;
        llvm::StringSet<> optionals;
        auto isDeep = tableFieldsOf(type, names, optionals) && names.size() > 2;
        auto number = [&](double value) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(value));
        };
        return callInspectHelper(location, "inspect_layout", INSPECT_LAYOUT_SOURCE, {V(marked), number(isDeep ? 3 : 2), number(0)}, genContext);
    }

    // The text of `console.dir`: what is inside `depth` others is not printed (what the layout counts from is 2 for the usual)
    ValueOrLogicalResult MLIRGenImpl::mlirGenInspectDeep(mlir::Location location, mlir::Value value, mlir::Value depth, const GenContext &genContext)
    {
        auto type = value.getType();
        auto marked = mlirGenInspectMarked(location, value, true, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(marked)
        if (!isInspectedWithMarks(type, genContext) && !isa<mlir_ts::StringType, mlir_ts::CharType>(mth.stripLiteralType(type)))
        {
            return marked;
        }

        auto number = [&](double value) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(value));
        };
        auto level = builder.create<mlir_ts::ArithmeticBinaryOp>(location, getNumberType(),
                                                                 builder.getI32IntegerAttr((int)SyntaxKind::MinusToken), number(2), depth);
        return callInspectHelper(location, "inspect_layout", INSPECT_LAYOUT_SOURCE, {V(marked), level, number(0)}, genContext);
    }

    // The cells of one row of `console.table`: for each its column, \x01, its text and \x02. A value with no fields has one of
    // the column \x03, which is `Values`
    ValueOrLogicalResult MLIRGenImpl::mlirGenTableRow(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(value.getType()))
        {
            CAST(value, location, getArrayType(constArrayType.getElementType()), value, genContext);
        }

        auto type = value.getType();
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && isUnionToldApartByTag(location, unionType, true, true))
        {
            return mlirGenOfUnionMember(location, getStringType(), value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                return mlirGenTableRow(location, memberValue, genContext);
            }, genContext);
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
            return conditionalValue(location, hasValue,
                [&]() -> ValueOrLogicalResult {
                    auto present = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), value);
                    return mlirGenTableRow(location, present, genContext);
                },
                [&](mlir::Type) -> ValueOrLogicalResult {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr("\x03\x01undefined\x02")));
                });
        }

        auto helperName = "table_row_" + std::to_string(MLIRHelper::hashOfType(type));
        auto start = "function __" + helperName + "<TTableRow>(__row: TTableRow): string {\n    let __s = \"\";\n";
        auto end = std::string("    return __s;\n}\n");
        if (isa<mlir_ts::ArrayType>(type))
        {
            return callInspectHelper(location, helperName, start +
                "    for (let __i = 0; __i < __row.length; __i++) __s += \"\" + __i + \"\\x01\" + __inspect_whole(__row[__i]) + \"\\x02\";\n" + end,
                value, genContext);
        }

        if (dictionaryClassInfoOf(type, genContext))
        {
            return callInspectHelper(location, helperName, start +
                "    for (const __k in __row) __s += __k + \"\\x01\" + __inspect_whole(__row[__k]!) + \"\\x02\";\n" + end, value, genContext);
        }

        SmallVector<std::string> names;
        llvm::StringSet<> optionals;
        if (tableFieldsOf(type, names, optionals))
        {
            std::string cells;
            for (auto &name : names)
            {
                auto quoted = quotedName(name);
                auto field = "__row[" + quoted + "]";
                cells += "    " + (optionals.contains(name) ? "if (" + field + " !== undefined) " : std::string()) + "__s += " + quoted
                       + " + \"\\x01\" + __inspect_whole(" + field + ") + \"\\x02\";\n";
            }

            return callInspectHelper(location, helperName, start + cells + end, value, genContext);
        }

        return callInspectHelper(location, helperName, start + "    __s += \"\\x03\\x01\" + __inspect_whole(__row) + \"\\x02\";\n" + end,
                                 value, genContext);
    }

    // `console.table(rows)`'s text (#2148, #2218): a row for each element of an array, a Map or a Set, each field of an object or
    // key of a record, and a column for each field of those. `columns`: the ones to show. Anything else is printed as console.log
    // prints it.
    ValueOrLogicalResult MLIRGenImpl::mlirGenTableText(mlir::Location location, mlir::Value value, mlir::Value columns,
                                                       const GenContext &genContext)
    {
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(value.getType()))
        {
            CAST(value, location, getArrayType(constArrayType.getElementType()), value, genContext);
        }

        // each row its name, \x04, its cells and \x05
        auto type = value.getType();
        std::string rows;
        std::string header = "(index)";
        SmallVector<std::string> names;
        llvm::StringSet<> optionals;
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        auto libraryClass = classType ? inspectedLibraryClass(classType) : std::string();
        if (isa<mlir_ts::ArrayType>(type))
        {
            rows = "    for (let __i = 0; __i < __rows.length; __i++) __s += \"\" + __i + \"\\x04\" + __table_row(__rows[__i]) + \"\\x05\";\n";
        }
        else if (libraryClass == "Map")
        {
            header = "(iteration index)";
            rows = "    let __i = 0;\n"
                   "    for (const __e of __rows) { __s += \"\" + __i + \"\\x04Key\\x01\" + __inspect_whole(__e[0]) + \"\\x02\\x03\\x01\" + "
                   "__inspect_whole(__e[1]) + \"\\x02\\x05\"; __i++; }\n";
        }
        else if (libraryClass == "Set")
        {
            header = "(iteration index)";
            rows = "    let __i = 0;\n"
                   "    for (const __e of __rows) { __s += \"\" + __i + \"\\x04\\x03\\x01\" + __inspect_whole(__e) + \"\\x02\\x05\"; __i++; }\n";
        }
        else if (dictionaryClassInfoOf(type, genContext))
        {
            rows = "    for (const __k in __rows) __s += __k + \"\\x04\" + __table_row(__rows[__k]!) + \"\\x05\";\n";
        }
        else if (tableFieldsOf(type, names, optionals))
        {
            for (auto &name : names)
            {
                auto quoted = quotedName(name);
                auto field = "__rows[" + quoted + "]";
                rows += "    " + (optionals.contains(name) ? "if (" + field + " !== undefined) " : std::string()) + "__s += " + quoted
                      + " + \"\\x04\" + __table_row(" + field + ") + \"\\x05\";\n";
            }
        }
        else
        {
            return mlirGenInspectString(location, value, false, genContext);
        }

        if (!ensureSourceHelper(location, "table_width", R"TS(
function __table_width<TTableText>(__t: TTableText): number {
    let __w = 0;
    for (let __i = 0; __i < __t.length; __i++) {
        const __b = <int>__t[__i] & 255;
        if (__b >= 128 && __b < 192) continue;
        __w += __b >= 227 ? 2 : 1;
    }
    return __w;
}
)TS", genContext))
        {
            return mlir::failure();
        }

        auto textOf = [&](StringRef text) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr(text.str()));
        };
        auto helperName = "table_" + std::to_string(MLIRHelper::hashOfType(type));
        auto rowsText = callInspectHelper(location, helperName,
            "function __" + helperName + "<TTable>(__rows: TTable): string {\n    let __s = \"\";\n" + rows + "    return __s;\n}\n",
            value, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(rowsText)

        // the columns asked for, each after a \x02
        auto shown = textOf("");
        if (columns)
        {
            CAST(columns, location, getArrayType(getStringType()), columns, genContext);
            auto columnsText = callInspectHelper(location, "table_shown",
                "function __table_shown<TShown>(__names: TShown): string {\n"
                "    let __s = \"\\x01\";\n"
                "    for (let __i = 0; __i < __names.length; __i++) __s += __names[__i] + \"\\x02\";\n"
                "    return __s;\n"
                "}\n", columns, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(columnsText)
            shown = V(columnsText);
        }

        return callInspectHelper(location, "table_layout", R"TS(
function __table_layout<TTableLayout>(__text: TTableLayout, __header: string, __shown: string): string {
    const __columns: string[] = [];
    const __names: string[] = [];
    const __rowOf: number[] = [];
    const __columnOf: string[] = [];
    const __cells: string[] = [];
    let __piece = "";
    let __column = "";
    for (let __i = 1; __i < __shown.length; __i++) {
        const __c = __shown[__i];
        if (__c != "\x02") { __piece += __c; continue; }
        __columns.push(__piece);
        __piece = "";
    }
    let __hasValues = false;
    for (let __i = 0; __i < __text.length; __i++) {
        const __c = __text[__i];
        if (__c == "\x04") { __names.push(__piece); __piece = ""; }
        else if (__c == "\x01") { __column = __piece; __piece = ""; }
        else if (__c == "\x02") {
            __rowOf.push(__names.length - 1);
            __columnOf.push(__column + "");
            __cells.push(__piece);
            __piece = "";
            if (__column == "\x03") __hasValues = true;
            else if (__shown.length == 0) {
                let __known = false;
                for (let __k = 0; __k < __columns.length; __k++) if (__columns[__k] == __column) __known = true;
                if (!__known) __columns.push(__column + "");
            }
        }
        else if (__c != "\x05") __piece += __c;
    }
    if (__hasValues) __columns.push("\x03");
    const __count = __columns.length + 1;
    const __all: string[] = [];
    __all.push(__header + "");
    for (let __k = 0; __k < __columns.length; __k++) __all.push((__columns[__k] == "\x03" ? "Values" : __columns[__k]) + "");
    let __at = 0;
    for (let __r = 0; __r < __names.length; __r++) {
        __all.push(__names[__r] + "");
        let __end = __at;
        while (__end < __cells.length && __rowOf[__end] == __r) __end++;
        for (let __k = 0; __k < __columns.length; __k++) {
            let __cell = "";
            for (let __i = __at; __i < __end; __i++) if (__columnOf[__i] == __columns[__k]) __cell = __cells[__i] + "";
            __all.push(__cell + "");
        }
        __at = __end;
    }
    const __widths: number[] = [];
    for (let __k = 0; __k < __count; __k++) {
        let __w = 0;
        for (let __i = __k; __i < __all.length; __i += __count) {
            const __one = __table_width(__all[__i]);
            if (__one > __w) __w = __one;
        }
        __widths.push(__w + 2);
    }
    let __top = "";
    let __middle = "";
    let __bottom = "";
    for (let __k = 0; __k < __count; __k++) {
        let __line = "";
        for (let __i = 0; __i < __widths[__k]; __i++) __line += "\u2500";
        __top += (__k == 0 ? "\u250c" : "\u252c") + __line;
        __middle += (__k == 0 ? "\u251c" : "\u253c") + __line;
        __bottom += (__k == 0 ? "\u2514" : "\u2534") + __line;
    }
    let __s = __top + "\u2510\n";
    for (let __i = 0; __i < __all.length; __i++) {
        const __k = __i % __count;
        const __cell = __all[__i];
        __s += "\u2502 " + __cell;
        for (let __n = __table_width(__cell) + 1; __n < __widths[__k]; __n++) __s += " ";
        if (__k == __count - 1) {
            __s += "\u2502\n";
            if (__i == __count - 1) __s += __middle + "\u2524\n";
        }
    }
    return __s + __bottom + "\u2518";
}
)TS", {V(rowsText), textOf(header), shown}, genContext);
    }

    // A value made a string as console.log prints it, Node's util.inspect: an array is `[ 1, 'a' ]`, an object literal
    // `{ a: 1 }`, -0 is "-0". `nested`: it is a part of a text that is laid out as a whole (`.inspect` in the helpers), a
    // string in quotes and arrays and objects with their marks
    mlir::Value MLIRGenImpl::enumAsObject(mlir::Location location, mlir::Value value)
    {
        auto enumType = dyn_cast<mlir_ts::EnumType>(value.getType());
        auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
        if (!enumType || !constantOp || !isa<mlir::DictionaryAttr>(constantOp.getValue()))
        {
            return mlir::Value();
        }

        SmallVector<std::pair<std::string, mlir::Attribute>> entries;
        enumKeysAndValues(enumType, entries);
        SmallVector<mlir_ts::FieldInfo> fields;
        SmallVector<mlir::Value> values;
        for (auto &[key, attribute] : entries)
        {
            mlir::Type type = getStringType();
            auto fieldValue = attribute;
            if (auto text = dyn_cast<mlir::StringAttr>(attribute))
            {
                fieldValue = getStringAttr(text.getValue());
            }
            else if (auto number = dyn_cast<mlir::IntegerAttr>(attribute))
            {
                type = number.getType();
            }
            else
            {
                type = getNumberType();
            }

            fields.push_back({MLIRHelper::TupleFieldName(key, builder.getContext()), type, false, mlir_ts::AccessLevel::Public});
            values.push_back(builder.create<mlir_ts::ConstantOp>(location, type, fieldValue));
        }

        return builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fields), values);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenInspectString(mlir::Location location, mlir::Value value, bool nested,
        const GenContext &genContext)
    {
        // `console.log(s[i])` past the end of the string
        if (mayBeMissingCharacter(value))
        {
            value = characterOrUndefined(location, value);
        }

        // `console.log(Color)` (#2204)
        if (auto members = enumAsObject(location, value))
        {
            value = members;
        }

        // (an `unknown` is a box as an `any` is: printed "[object Object]", #2281)
        if (isa<mlir_ts::UnknownType>(value.getType()) || isBoxedObject(value.getType()))
        {
            CAST(value, location, getAnyType(), value, genContext);
        }

        auto type = value.getType();
        auto marked = mlirGenInspectMarked(location, value, nested, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(marked)
        if (nested || !isInspectedWithMarks(type, genContext))
        {
            return marked;
        }

        auto zero = [&]() -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(0.0));
        };
        return callInspectHelper(location, "inspect_layout", INSPECT_LAYOUT_SOURCE, {V(marked), zero(), zero()}, genContext);
    }

    // whether the text mlirGenInspectMarked makes of a value of this type may have marks in it
    bool MLIRGenImpl::isInspectedWithMarks(mlir::Type type, const GenContext &genContext)
    {
        type = mth.stripLiteralType(type);
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return isInspectedWithMarks(optionalType.getElementType(), genContext);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return isInspectedWithMarks(member, genContext); });
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            return dictionaryClassInfoOf(type, genContext) || isMatchObjectOrNull(type) || !inspectedLibraryClass(classType).empty();
        }

        return isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType,
                   mlir_ts::InterfaceType, mlir_ts::AnyType, mlir_ts::UnknownType>(type)
            || isMatchObjectOrNull(type);
    }

    // A class of the library console.log prints by what it holds: its name in JavaScript (`Map`, `Uint8Array`), or none
    std::string MLIRGenImpl::inspectedLibraryClass(mlir_ts::ClassType classType)
    {
        auto name = classType.getName().getValue();
        auto [generic, argument] = name.split('<');
        if (!defaultLibClassNames.contains(generic))
        {
            return "";
        }

        if (generic == "Map" || generic == "Set")
        {
            return argument.empty() ? "" : generic.str();
        }

        if (generic == "Date" || generic == "RegExp")
        {
            return argument.empty() ? generic.str() : "";
        }

        if (generic == "TypedArray")
        {
            return llvm::StringSwitch<std::string>(argument.rtrim('>'))
                .Cases({"si8", "s8", "i8"}, "Int8Array").Cases({"ui8", "u8"}, "Uint8Array")
                .Cases({"si16", "s16", "i16"}, "Int16Array").Cases({"ui16", "u16"}, "Uint16Array")
                .Cases({"si32", "s32", "i32"}, "Int32Array").Cases({"ui32", "u32"}, "Uint32Array")
                .Cases({"si64", "s64", "i64"}, "BigInt64Array").Cases({"ui64", "u64"}, "BigUint64Array")
                .Case("f32", "Float32Array").Case("f64", "Float64Array").Default("");
        }

        if (generic == "ConvertingTypedArray")
        {
            return llvm::StringSwitch<std::string>(argument.rtrim('>'))
                .Cases({"ui8", "u8"}, "Uint8ClampedArray").Cases({"ui16", "u16"}, "Float16Array").Default("");
        }

        return "";
    }

    // A value's text before its layout (INSPECT_LAYOUT_SOURCE). What has no form of its own is made a string as String()
    // makes it.
    ValueOrLogicalResult MLIRGenImpl::mlirGenInspectMarked(mlir::Location location, mlir::Value value, bool nested,
        const GenContext &genContext)
    {
        auto stringType = getStringType();
        // an `object` (a field, an element): the box an `any` is (#2641)
        if (isBoxedObject(value.getType()))
        {
            CAST(value, location, getAnyType(), value, genContext);
        }

        auto type = value.getType();
        auto plainType = mth.stripLiteralType(type);

        // `print(null)`: a value that can only be null prints as such (strict null mode refuses its cast to a
        // string, which is about storing null in one - #1197)
        if (isa<mlir_ts::NullType>(plainType))
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("null")));
        }

        // a char is a string of one (`Array.from("abc")` is `[ 'a', 'b', 'c' ]`; it printed `[ a, b, c ]`)
        if (isa<mlir_ts::StringType, mlir_ts::CharType>(plainType))
        {
            if (!isa<mlir_ts::StringType>(type))
            {
                CAST(value, location, stringType, value, genContext);
            }

            if (!nested)
            {
                return V(value);
            }

            // its quotes and escapes as Node's (#2143): `"` when it has a `'`, a backtick when it has both; what is no text as
            // `\n` or `\x1B`. Its line breaks are marked, for the layout
            return callInspectHelper(location, "inspect_string", R"TS(
function __inspect_string<TInspectText>(__v: TInspectText): string {
    if (__v == null) return "null";
    let __single = false;
    let __double = false;
    let __tick = false;
    let __plain = true;
    let __lines = false;
    for (let __i = 0; __i < __v.length; __i++) {
        const __c = __v[__i];
        const __b = <int>__c & 255;
        if (__c == "'") __single = true;
        else if (__c == "\"") __double = true;
        else if (__c == "`" || (__c == "$" && __i + 1 < __v.length && __v[__i + 1] == "{")) __tick = true;
        else if (__c == "\\" || __b < 32 || __b == 127) __plain = false;
        if (__c == "\n" && __i + 1 < __v.length) __lines = true;
    }
    const __q = !__single ? "'" : !__double ? "\"" : !__tick ? "`" : "'";
    if (__plain && !(__single && __q == "'")) return __q + __v + __q;
    let __s = (__lines ? "\x04" : "") + __q;
    for (let __i = 0; __i < __v.length; __i++) {
        const __c = __v[__i];
        const __b = <int>__c & 255;
        if (__c == "\n") { __s += "\\n"; if (__i + 1 < __v.length) __s += "\x05" + __q; }
        else if (__c == "\t") __s += "\\t";
        else if (__c == "\r") __s += "\\r";
        else if (__b == 8) __s += "\\b";
        else if (__b == 12) __s += "\\f";
        else if (__c == "\\") __s += "\\\\";
        else if (__c == "'" && __q == "'") __s += "\\'";
        else if (__b < 32 || __b == 127) __s += (__b == 127 ? "\\x7" : __b < 16 ? "\\x0" : "\\x1") + "0123456789ABCDEF"[__b & 15];
        else __s += __c;
    }
    return __lines ? __s + __q + "\x04" : __s + __q;
}
)TS", value, genContext);
        }

        // a member of an enum of strings (`Object.values(Dir)`): the string (#2165)
        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type); enumType && isa<mlir_ts::StringType>(mth.stripLiteralType(enumType.getElementType())))
        {
            CAST(value, location, stringType, value, genContext);
            return mlirGenInspectMarked(location, value, nested, genContext);
        }

        // a bigint is `15n` (#2142)
        if (isa<mlir_ts::BigIntType>(plainType))
        {
            CAST(value, location, stringType, value, genContext);
            return concatStrings(location, {value, builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("n"))});
        }

        // a class itself is `[class Q]`, `[class R extends Q]` (#2137: its pointer was read as an object's)
        if (auto heldClass = inspectedClassItself(value))
        {
            auto nameOf = [](ClassInfo::TypePtr info) { return info->fullName.str().substr(0, info->fullName.find('<')); };
            auto shortName = [](StringRef name) {
                auto last = name.rsplit('.').second.empty() ? name : name.rsplit('.').second;
                return last.substr(0, last.find(CLASS_EXPRESSION_COPY_MARK)).str();
            };
            auto text = "[class " + shortName(nameOf(heldClass))
                + (heldClass->baseClasses.empty() ? "" : " extends " + shortName(nameOf(heldClass->baseClasses.front()))) + "]";
            return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(text)));
        }

        if (isMatchObjectOrNull(type))
        {
            auto arrayValue = mlirGenMatchAsArray(location, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(arrayValue)
            return mlirGenInspectMarked(location, V(arrayValue), nested, genContext);
        }

        if (isa<mlir_ts::NumberType>(plainType))
        {
            if (!isa<mlir_ts::NumberType>(type))
            {
                CAST(value, location, plainType, value, genContext);
            }

            return callInspectHelper(location, "inspect_number",
                "function __inspect_number<TInspectNumber>(__n: TInspectNumber): string { return __n == 0 && 1 / __n < 0 ? \"-0\" : \"\" + __n; }",
                value, genContext);
        }

        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            CAST(value, location, getArrayType(constArrayType.getElementType()), value, genContext);
            type = value.getType();
        }

        // a union is printed as the member it holds (`[ 3, { a: 4 } ]`, `[ 1, 'a' ]`): told apart by its tag; null and
        // undefined members print as their names
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && isUnionToldApartByTag(location, unionType, true, true))
        {
            return mlirGenOfUnionMember(location, stringType, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(memberValue.getType()))
                {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr(isa<mlir_ts::NullType>(memberValue.getType()) ? "null" : "undefined")));
                }

                return mlirGenInspectMarked(location, memberValue, nested, genContext);
            }, genContext);
        }

        // one with a function (`number | string | ((args: Val[]) => Val)`), as an `any` holding it is
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && compileOptions.memoryModel != MemoryModelOwn
            && llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return mth.isAnyFunctionType(member); }))
        {
            mlir::Type baseType;
            if (mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                CAST(value, location, getAnyType(), value, genContext);
                return mlirGenInspectMarked(location, value, nested, genContext);
            }
        }

        // `number[] | null`, one pointer with no tag: "null", or the array (it was a cast that is not there)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type baseType;
            // `"a" | "b"`, held as a string: in quotes inside an array, as any other string (#2165)
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType) && isa_and_nonnull<mlir_ts::StringType>(baseType))
            {
                auto text = builder.create<mlir_ts::CastOp>(location, stringType, value);
                return mlirGenInspectMarked(location, text, nested, genContext);
            }

            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType) && isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(baseType))
            {
                return nullableToString(location, value, baseType, [&](mlir::Value present) {
                    return mlirGenInspectMarked(location, present, nested, genContext);
                }, genContext);
            }
        }

        // one that may be missing: "undefined", or as what it is (a string in an object was printed without its quotes)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type); optionalType && !mth.isAnyFunctionType(optionalType.getElementType()))
        {
            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
            return conditionalValue(location, hasValue,
                [&]() -> ValueOrLogicalResult {
                    auto present = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), value);
                    return mlirGenInspectMarked(location, present, nested, genContext);
                },
                [&](mlir::Type) -> ValueOrLogicalResult {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr("undefined")));
                });
        }

        // a dictionary (`Record<string, number>`): its entries, as an object's fields (it was no value to print)
        if (dictionaryClassInfoOf(type, genContext))
        {
            return callInspectHelper(location, "inspect_dictionary",
                "function __inspect_dictionary<TInspectDictionary>(__d: TInspectDictionary): string {\n"
                "    let __s = \"\\x01Object\\x02{\";\n"
                "    for (const __k in __d) __s += \"\\x02\" + __inspect_key(__k) + \": \" + __inspect(__d[__k]);\n"
                "    return __s + \"\\x03\";\n"
                "}\n",
                value, genContext);
        }

        // the library's Map and Set: their keys and values as an array's elements are (`Map(1) { 'k' => [ 1, 2 ] }`); their
        // toString gave a string without its quotes and an object as "[object Object]" (#2134)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto name = inspectedLibraryClass(classType);
            if (name == "Map")
            {
                return callInspectHelper(location, "inspect_map",
                    "function __inspect_map<TInspectMap>(__m: TInspectMap): string {\n"
                    "    let __s = \"\\x01Map\\x02Map(\" + __m.size + \") {\";\n"
                    "    let __n = 0;\n"
                    "    __m.forEach((__v, __k) => { if (__n < 100) __s += \"\\x02\" + __inspect(__k) + \" => \" + __inspect(__v); __n++; });\n"
                    "    if (__n > 100) __s += \"\\x02... \" + (__n - 100) + \" more item\" + (__n > 101 ? \"s\" : \"\");\n"
                    "    return __s + \"\\x03\";\n"
                    "}\n",
                    value, genContext);
            }

            if (name == "Set")
            {
                return callInspectHelper(location, "inspect_set",
                    "function __inspect_set<TInspectSet>(__m: TInspectSet): string {\n"
                    "    let __s = \"\\x01Set\\x02Set(\" + __m.size + \") {\";\n"
                    "    let __n = 0;\n"
                    "    __m.forEach((__v) => { if (__n < 100) __s += \"\\x02\" + __inspect(__v); __n++; });\n"
                    "    if (__n > 100) __s += \"\\x02... \" + (__n - 100) + \" more item\" + (__n > 101 ? \"s\" : \"\");\n"
                    "    return __s + \"\\x03\";\n"
                    "}\n",
                    value, genContext);
            }

            // (#2139)
            if (name == "Date")
            {
                return callInspectHelper(location, "inspect_date",
                    "function __inspect_date<TInspectDate>(__d: TInspectDate): string {\n"
                    "    const __time = __d.getTime();\n"
                    "    return __time != __time ? \"Invalid Date\" : __d.toISOString();\n"
                    "}\n",
                    value, genContext);
            }

            // (#2140)
            if (name == "RegExp")
            {
                return callInspectHelper(location, "inspect_regexp",
                    "function __inspect_regexp<TInspectRegExp>(__r: TInspectRegExp): string { return __r.toString(); }\n", value, genContext);
            }

            // (#2141)
            if (!name.empty())
            {
                std::string suffix(StringRef(name).starts_with("Big") ? "n" : "");
                return callInspectHelper(location, "inspect_" + name,
                    "function __inspect_" + name + "<TInspectTyped>(__a: TInspectTyped): string {\n"
                    "    let __s = \"\\x01" + name + "\\x02" + name + "(\" + __a.length + \") [\";\n"
                    "    for (let __i = 0; __i < __a.length && __i < 100; __i++) __s += \"\\x02\" + __inspect(__a[__i]) + \"" + suffix + "\";\n"
                    "    if (__a.length > 100) __s += \"\\x02... \" + (__a.length - 100) + \" more item\" + (__a.length > 101 ? \"s\" : \"\");\n"
                    "    return __s + \"\\x03\";\n"
                    "}\n",
                    value, genContext);
            }
        }

        if (isa<mlir_ts::ArrayType>(type))
        {
            return callInspectHelper(location, "inspect_array",
                "function __inspect_array<TInspectArray>(__a: TInspectArray[]): string {\n"
                "    let __s = \"\\x01Array\\x02[\";\n"
                "    for (let __i = 0; __i < __a.length && __i < 100; __i++) __s += \"\\x02\" + __inspect(__a[__i]);\n"
                "    if (__a.length > 100) __s += \"\\x02... \" + (__a.length - 100) + \" more item\" + (__a.length > 101 ? \"s\" : \"\");\n"
                "    return __s + \"\\x03\";\n"
                "}\n",
                value, genContext);
        }

        // an object literal is printed as its fields, a toString among them or not, as Node prints one
        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return castTupleToString(location, value, mth.convertConstTupleTypeToTupleType(constTupleType),
                                     constTupleType.getFields(), true, genContext);
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            // (one that holds itself, `type Ast = number | [string, Ast, Ast]`: its text made inline has no end, #2223)
            auto holdsItself = llvm::any_of(tupleType.getFields(), [](auto &field) { return !!MLIRTypeHelper::boxedAliasBody(field.type); });
            if (holdsItself && llvm::is_contained(typesBeingPrinted, type))
            {
                return callInspectOwnHelper(location, value, genContext);
            }

            if (holdsItself)
            {
                typesBeingPrinted.push_back(type);
            }

            auto popPrinted = llvm::make_scope_exit([&]() {
                if (holdsItself)
                {
                    typesBeingPrinted.pop_back();
                }
            });
            return castTupleToString(location, value, tupleType, tupleType.getFields(), true, genContext);
        }

        // an object literal with a method in it (`{ a: 1, f() {} }`): its fields read through it
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            ArrayRef<mlir_ts::FieldInfo> storageFields;
            if (auto storageTupleType = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                storageFields = storageTupleType.getFields();
            }
            else if (auto objectStorageType = dyn_cast<mlir_ts::ObjectStorageType>(objectType.getStorageType()))
            {
                storageFields = objectStorageType.getFields();
            }

            // `{}`, with no field to print (`[{}]`)
            if (storageFields.empty() && isa<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("{}")));
            }

            if (!storageFields.empty())
            {
                if (llvm::is_contained(typesBeingPrinted, type))
                {
                    return callInspectOwnHelper(location, value, genContext);
                }

                typesBeingPrinted.push_back(type);
                auto popPrinted = llvm::make_scope_exit([&]() { typesBeingPrinted.pop_back(); });

                SmallVector<std::pair<mlir::Attribute, mlir::Value>> fieldValues;
                for (auto &field : storageFields)
                {
                    // (a number too, `{ 1: "a" }`: it was left out, #2385)
                    if (!isa_and_nonnull<mlir::StringAttr, mlir::IntegerAttr, mlir::FloatAttr>(field.id))
                    {
                        continue;
                    }

                    // a method is printed by its name only (fieldsToString): not read (bound) for nothing
                    // (one that may be missing is read, to know whether it is there)
                    if (mth.isAnyFunctionType(field.type) && !isa<mlir_ts::OptionalType>(field.type))
                    {
                        fieldValues.push_back({field.id, builder.create<mlir_ts::UndefOp>(location, field.type)});
                        continue;
                    }

                    auto fieldValue = mlirGenPropertyAccessExpression(location, value, field.id, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                    fieldValues.push_back({field.id, V(fieldValue)});
                }

                return fieldsToString(location, fieldValues, genContext);
            }
        }

        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            return castInterfaceToString(location, value, interfaceType, true, genContext);
        }

        // what an `any` holds is known at run time: the helper reads its `typeof` (-mm=own's: callAnyStringHelper)
        if (isa<mlir_ts::AnyType>(type))
        {
            return callAnyStringHelper(location, value, true, nested, genContext);
        }

        // (functions of different types, `[named, arrow]`: a union with no tag, whose pointer was read as a text, #2168)
        // (...and `(() => number) | null`, #2168's too)
        auto functionsUnion = dyn_cast<mlir_ts::UnionType>(type);
        auto isFunctionOrNull = [&](mlir::Type member) { return mth.isAnyFunctionType(member) || isa<mlir_ts::NullType>(member); };
        if (mth.isAnyFunctionType(type)
            || (functionsUnion && llvm::all_of(functionsUnion.getTypes(), isFunctionOrNull)))
        {
            // one that may be missing - a field `cb?: () => void`, what a Map gives - was printed as a function
            if (!value.getDefiningOp<mlir_ts::SymbolRefOp>() && !genContext.allowPartialResolve && !printsPresentFunction)
            {
                auto orNull = functionsUnion
                    && llvm::any_of(functionsUnion.getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); });
                CAST_A(isThere, location, getBooleanType(), value, genContext);
                return conditionalValue(location, isThere,
                    [&]() -> ValueOrLogicalResult {
                        MLIRValueGuard<bool> presentGuard(printsPresentFunction);
                        printsPresentFunction = true;
                        return mlirGenInspectMarked(location, value, nested, genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(orNull ? "null" : "undefined")));
                    });
            }

            std::string name;
            if (auto symbolRefOp = value.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                name = symbolRefOp.getIdentifier().str();
            }
            else if (auto text = genContext.allowPartialResolve ? mlir::Value() : functionNameText(location, value))
            {
                return text;
            }

            // (an arrow's, or a function expression's, own name is the compiler's: `.afL1C13FH...`, #2168)
            if (StringRef(name).starts_with("."))
            {
                name.clear();
            }

            // (`Math.max` is "max", a generic's name is without its type arguments)
            name = StringRef(name).take_until([](char c) { return c == '<'; }).rsplit('.').second.empty()
                ? StringRef(name).take_until([](char c) { return c == '<'; }).str()
                : StringRef(name).take_until([](char c) { return c == '<'; }).rsplit('.').second.str();

            return V(builder.create<mlir_ts::ConstantOp>(location, stringType,
                getStringAttr(name.empty() ? "[Function (anonymous)]" : "[Function: " + name + "]")));
        }

        return cast(location, stringType, value, genContext);
    }

    // A value of a type that holds itself (`type T = { v: number; l?: T }`, #2144), met in its own text: that text is made
    // inline, and the type nests without end, so it is a call of a function of the type, whose body has it inline again. Four
    // calls deep it is too deep to be printed (INSPECT_LAYOUT_SOURCE): an object that holds itself ends there too.
    ValueOrLogicalResult MLIRGenImpl::callInspectOwnHelper(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        auto helperName = "inspect_own_" + std::to_string(MLIRHelper::hashOfType(value.getType()));
        // (what is too deep is told an array from an object: a tuple is one)
        std::string tooDeep = isa<mlir_ts::TupleType>(value.getType()) ? "\\x01Array\\x02[\\x02\\x03" : "\\x01Object\\x02{\\x02\\x03";
        return callInspectHelper(location, helperName,
            "function __" + helperName + "<TInspectOwn>(__o: TInspectOwn): string {\n"
            "    let __s = \"" + tooDeep + "\";\n"
            "    if (__inspect_enter(1) < 4) __s = __inspect_own(__o);\n"
            "    __inspect_enter(-1);\n"
            "    return __s;\n"
            "}\n", value, genContext);
    }

    // `.inspect_enter(by)`: how many of those calls there are now, one more or one less. A number of the module's own.
    mlir::Value MLIRGenImpl::mlirGenInspectEnter(mlir::Location location, mlir::Value by, const GenContext &genContext)
    {
        auto numberType = getNumberType();
        const auto *name = ".inspect_depth";
        if (!theModule.lookupSymbol(name))
        {
            mlir::OpBuilder::InsertionGuard insertGuard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            auto globalOp = builder.create<mlir_ts::GlobalOp>(location, numberType, false, name, mlir::LLVM::Linkage::Internal);
            builder.createBlock(&globalOp.getInitializerRegion());
            auto zero = builder.create<mlir_ts::ConstantOp>(location, numberType, builder.getF64FloatAttr(0.0));
            builder.create<mlir_ts::GlobalResultOp>(location, mlir::ValueRange{zero});
        }

        auto address = builder.create<mlir_ts::AddressOfOp>(location, mlir_ts::RefType::get(numberType), name, mlir::IntegerAttr());
        auto depth = builder.create<mlir_ts::LoadOp>(location, numberType, address);
        auto now = builder.create<mlir_ts::ArithmeticBinaryOp>(location, numberType,
                                                               builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), depth, by);
        builder.create<mlir_ts::StoreOp>(location, now, address);
        return now;
    }

    // An interface printed: its `toString` when it has one, as a class's is; else its fields, read
    // through it, as an object literal's are (`{ n: 3 }`), those of the interfaces it extends first;
    // and null as "null".
    ValueOrLogicalResult MLIRGenImpl::castInterfaceToString(mlir::Location location, mlir::Value value,
        mlir_ts::InterfaceType interfaceType, bool inspect, const GenContext &genContext)
    {
        auto stringType = getStringType();
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        if (!interfaceInfo)
        {
            return mlir::failure();
        }


        if (llvm::is_contained(typesBeingPrinted, mlir::Type(interfaceType)))
        {
            return callInspectOwnHelper(location, value, genContext);
        }

        typesBeingPrinted.push_back(interfaceType);
        auto popPrinted = llvm::make_scope_exit([&]() { typesBeingPrinted.pop_back(); });

        auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
        auto isNull = builder.create<mlir_ts::LogicalBinaryOp>(
            location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), value, nullValue);
        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{stringType}, isNull, true);

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{
            builder.create<mlir_ts::ConstantOp>(location, stringType, builder.getStringAttr(NULL_NAME))});

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        mlir::Value text;
        if (interfaceInfo->findMethod(TO_STRING))
        {
            auto result = mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            text = V(result);
            if (text.getType() != stringType)
            {
                CAST(text, location, stringType, text, genContext);
            }
        }
        else if (!inspect && compileOptions.memoryModel != MemoryModelOwn)
        {
            // the object's own `toString`, found at run time as an `any`'s is (#2268), else "[object Object]"
            CAST_A(box, location, getAnyType(), value, genContext);
            auto objectText = callAnyStringHelper(location, box, false, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(objectText)
            text = V(objectText);
        }
        else if (!inspect)
        {
            // String() of an object with no toString: "[object Object]", as JavaScript's (console.log prints its fields)
            text = builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("[object Object]"));
        }
        else
        {
            llvm::SmallVector<InterfaceFieldInfo> fields;
            std::function<void(InterfaceInfo::TypePtr)> collect = [&](InterfaceInfo::TypePtr info) {
                for (auto &extent : info->extends)
                {
                    collect(std::get<1>(extent));
                }

                fields.append(info->fields.begin(), info->fields.end());
            };
            collect(interfaceInfo);

            SmallVector<std::pair<mlir::Attribute, mlir::Value>> fieldValues;
            for (auto &field : fields)
            {
                if (!isa_and_nonnull<mlir::StringAttr, mlir::IntegerAttr, mlir::FloatAttr>(field.id))
                {
                    continue;
                }

                auto fieldValue = mlirGenPropertyAccessExpression(location, value, field.id, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                fieldValues.push_back({field.id, V(fieldValue)});
            }

            auto result = fieldsToString(location, fieldValues, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            text = V(result);
        }

        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{text});
        builder.setInsertionPointAfter(ifOp);
        return V(ifOp.getResults().front());
    }

    ValueOrLogicalResult MLIRGenImpl::generatingStaticNewCtorForClass(mlir::Location location, ClassInfo::TypePtr classInfo, int posIndex, mlir::Type fieldType, const GenContext &genContext)
    {
        if (auto classConstrMethodInfo = classInfo->findMethod(CONSTRUCTOR_NAME))
        {
            // a class of constructor overloads given for a construct signature (`{ new (): T }`): the overload of as
            // many parameters as the signature has, else the first that takes them (it was the first declared,
            // called with arguments missing, #1795); the made function's `new this(...)` picks it by its arguments
            if (auto fieldFuncType = dyn_cast_or_null<mlir_ts::FunctionType>(fieldType))
            {
                auto wanted = fieldFuncType.getNumInputs();
                MethodInfo *sameCount = nullptr;
                for (auto &method : classInfo->methods)
                {
                    if (method.isStatic || cppOverloadedName(method.name) != CONSTRUCTOR_NAME || !method.funcType
                        || method.funcType.getNumInputs() == 0)
                    {
                        continue;
                    }

                    if (method.funcType.getNumInputs() - 1 == wanted)
                    {
                        sameCount = &method;
                        break;
                    }
                }

                if (sameCount)
                {
                    classConstrMethodInfo = sameCount;
                }
            }

            // a construct signature with no result type written (`f: { new(x: number) }`) returns `unknown`: the made
            // object is boxed into it, as any value given to `unknown` is, which is what owns it (TSLANG 169)
            mlir::Type resultType = classInfo->classType;
            std::string ownerName = classInfo->fullName.str();
            if (auto fieldFuncType = dyn_cast_or_null<mlir_ts::FunctionType>(fieldType);
                fieldFuncType && fieldFuncType.getNumResults() == 1
                && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(fieldFuncType.getResult(0)))
            {
                resultType = fieldFuncType.getResult(0);
                ownerName += isa<mlir_ts::AnyType>(resultType) ? ".any" : ".unknown";
            }
            else if (fieldFuncType && fieldFuncType.getNumResults() == 1
                && fieldFuncType.getResult(0) != classInfo->classType)
            {
                // a construct signature returning another type (`c: { new (x: number): Pt }`, Pt an interface): the
                // field holds a function returning that type, so the made object is cast to it here; returned as the
                // class, its caller read the class reference as the interface (TSLANG 213)
                resultType = fieldFuncType.getResult(0);
                ownerName += ".";
                ownerName += to_print(resultType);
            }

            auto funcWithReturnClass = getFunctionType(
                classConstrMethodInfo->funcType.getInputs().slice(1) /*to remove this*/, 
                {resultType}, 
                classConstrMethodInfo->funcType.isVarArg());
            auto foundNewCtoreStaticMethodFullName = generateSynthMethodToCallNewCtor(location, classInfo, ownerName, posIndex, funcWithReturnClass, 0, genContext);
            if (foundNewCtoreStaticMethodFullName.empty())
            {
                return mlir::failure();
            }

            auto symbOp = builder.create<mlir_ts::SymbolRefOp>(
                location, funcWithReturnClass,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), foundNewCtoreStaticMethodFullName));
        
            return V(symbOp);
        }
        else
        {
            emitError(location) << TSLANG_CODE(20330) << "constructor can't be found";
            return mlir::failure();
        }
    }

    ValueOrLogicalResult MLIRGenImpl::castClassToTuple(mlir::Location location, mlir::Value value, mlir_ts::ClassType classType, 
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, const GenContext &genContext)
    {
        // (a tuple's elements have no names to find in it)
        if (llvm::any_of(fields, [](auto &field) { return !field.id; }))
        {
            emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to "
                                << to_print(mlir_ts::TupleType::get(builder.getContext(), fields)) << " is not supported";
            return mlir::failure();
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        assert(classInfo);

        // a type literal's methods (`const d: { describe(): string } = new Sq()`, #1954): the class's own, called on the
        // class object - a literal `{ describe(...) { return c.describe(...); } }` made by a helper. The method itself
        // in the field would be called with the literal as its `this`. Not under -mm=own (the literal captures the
        // object), nor for a method with a rest parameter, nor a literal with fields too: they would be copies while
        // the methods see the object (`d.side = 4` not seen by `d.describe()`), which is refused below as before
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            auto isName = [](StringRef name) {
                return !name.empty() && (isalpha(name[0]) || name[0] == '_' || name[0] == '$')
                       && llvm::all_of(name, [](char c) { return isalnum(c) || c == '_' || c == '$'; });
            };

            auto hasMethodField = false;
            auto unsupported = false;
            for (auto &fieldInfo : fields)
            {
                auto fieldName = dyn_cast<mlir::StringAttr>(fieldInfo.id);
                auto foundField = false;
                classInfo->findField(fieldInfo.id, foundField);
                if (foundField)
                {
                    unsupported = true;
                    continue;
                }

                auto methodIndex = fieldName ? classInfo->getMethodIndex(fieldName.getValue()) : -1;
                if (methodIndex < 0)
                {
                    unsupported = true;
                    continue;
                }

                auto &method = classInfo->methods[methodIndex];
                unsupported |= method.isStatic || !method.funcType || method.funcType.isVarArg() || method.funcType.getNumInputs() == 0
                               || method.funcType.getNumResults() > 1 || !isName(fieldName.getValue());
                hasMethodField = true;
            }

            if (hasMethodField && !unsupported)
            {
                auto targetType = mlir_ts::TupleType::get(builder.getContext(), fields);
                auto helperName = "cls2lit_" + std::to_string(MLIRHelper::hashOfType(targetType) ^ (MLIRHelper::hashOfType(classType) * 31));
                auto funcNameStr = "." + helperName;
                auto funcName = StringRef(funcNameStr).copy(stringAllocator);
                removeGenericFunctionMap(funcName);

                GenContext funcCallGenContext(genContext);
                // (an object of it: a tuple copy would lose what the methods capture)
                funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", mlir_ts::ObjectType::get(targetType));
                funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_CLS2LIT_CLASS", classType);

                stringstream ss;
                ss << S("function __") << stows(helperName) << S("<T, C>(c: C) : T {\nreturn {");
                auto first = true;
                for (auto [fieldIndex, fieldInfo] : enumerate(fields))
                {
                    auto name = mlir::cast<mlir::StringAttr>(fieldInfo.id).getValue();
                    if (!first)
                    {
                        ss << S(", ");
                    }

                    first = false;
                    auto &method = classInfo->methods[classInfo->getMethodIndex(name)];
                    auto params = method.funcType.getInputs().drop_front();
                    // (a method, not an arrow: an arrow in a method's field is called with the literal where its
                    // captures are)
                    ss << stows(name.str()) << S("(");
                    for (auto [paramIndex, paramType] : enumerate(params))
                    {
                        auto alias = "TYPE_CLS2LIT_" + std::to_string(fieldIndex) + "_" + std::to_string(paramIndex);
                        funcCallGenContext.typeAliasMap.insert_or_assign(alias, paramType);
                        ss << (paramIndex ? S(", ") : S("")) << S("p") << paramIndex << S(": ") << stows(alias);
                    }

                    ss << S(") { return c.") << stows(name.str()) << S("(");
                    for (auto paramIndex : llvm::seq<size_t>(0, params.size()))
                    {
                        ss << (paramIndex ? S(", ") : S("")) << S("p") << paramIndex;
                    }

                    ss << S("); }");
                }

                ss << S("};\n}\n");

                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;
                if (mlir::failed(parsePartialStatements(ss.str())))
                {
                    return mlir::failure();
                }

                auto funcResult = resolveIdentifier(location, funcName, genContext);
                if (!funcResult)
                {
                    return mlir::failure();
                }

                SmallVector<mlir::Value, 4> operands;
                operands.push_back(value);
                NodeFactory nf(NodeFactoryFlags::None);
                return mlirGenCallExpression(location, funcResult,
                                             {nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
                                              nf.createTypeReferenceNode(nf.createIdentifier(S("TYPE_CLS2LIT_CLASS")).as<Node>())},
                                             operands, funcCallGenContext);
            }
        }

        // a dictionary (`Object.fromEntries(...) as { a: number }`, #2151): the object of its entries of these names
        if (dictionaryClassInfoOf(classType, genContext) && !fields.empty()
            && llvm::all_of(fields, [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); }))
        {
            SmallVector<mlir::Value> entries;
            for (auto &fieldInfo : fields)
            {
                auto name = mlir::cast<mlir::StringAttr>(fieldInfo.id).getValue();
                auto key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr(name));
                auto entryResult = mlirGenDictionaryEntry(location, value, key, false, genContext);
                if (!entryResult)
                {
                    return mlir::failure();
                }

                auto entry = *entryResult;
                EXIT_IF_FAILED_OR_NO_VALUE(entry)
                CAST_A(fieldValue, location, fieldInfo.type, V(entry), genContext);
                entries.push_back(fieldValue);
            }

            SmallVector<::mlir::typescript::FieldInfo> entryFields(fields.begin(), fields.end());
            return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(entryFields), entries));
        }

        auto newCtorAttr = MLIRHelper::TupleFieldName(NEW_CTOR_METHOD_NAME, builder.getContext());
        SmallVector<mlir::Value> values;
        for (auto [posIndex, fieldInfo] : enumerate(fields))
        {
            auto foundField = false;                                        
            auto classFieldInfo = classInfo->findField(fieldInfo.id, foundField);
            // a @weak field read through an object type would skip its check and its count (own spec 93)
            if (auto fieldName = dyn_cast<mlir::StringAttr>(fieldInfo.id);
                foundField && fieldName && compileOptions.memoryModel == MemoryModelOwn &&
                classInfo->isWeakField(fieldName.getValue()))
            {
                emitError(location) << TSLANG_CODE(20331) << "'" << classInfo->name << "' cannot be seen as '" << to_print(mlir_ts::TupleType::get(builder.getContext(), fields))
                                    << "': its field '" << fieldName.getValue() << "' is @" WEAK_DECORATOR;
                return mlir::failure();
            }

            if (!foundField)
            {
                // TODO: generate method wrapper for calling new/ctor method
                if (fieldInfo.id == newCtorAttr)
                {
                    auto newCtorSymbOp = generatingStaticNewCtorForClass(location, classInfo, posIndex, fieldInfo.type, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(newCtorSymbOp)
                    values.push_back(newCtorSymbOp);
                    continue;
                }

                // a class object with accessors given to a type literal's `get foo()` / `set foo(v)`, which is a
                // field: a copy of it could not call the setter (TSLANG 167)
                if (auto fieldName = dyn_cast<mlir::StringAttr>(fieldInfo.id);
                    fieldName && classInfo->getAccessorIndex(fieldName.getValue()) >= 0)
                {
                    emitError(location) << TSLANG_CODE(20332) << "'" << classInfo->name << "' can't be given to a type literal, where its accessor '"
                                        << fieldName.getValue()
                                        << "' is a field its accessors would not be called through: declare the type as "
                                           "an interface, or give the class itself";
                    return mlir::failure();
                }

                // a method of the class, where the helper above is not made (-mm=own, fields beside it, a rest parameter)
                if (auto fieldName = dyn_cast<mlir::StringAttr>(fieldInfo.id);
                    fieldName && classInfo->getMethodIndex(fieldName.getValue()) >= 0)
                {
                    emitError(location) << TSLANG_CODE(20333) << "'" << classInfo->name
                                        << "' can't be given to a type literal whose method '" << fieldName.getValue()
                                        << "' is its method"
                                        << (compileOptions.memoryModel == MemoryModelOwn ? " under -mm=own"
                                                                                         : " beside fields, or one with a rest parameter")
                                        << ": declare the type as an interface, or give the class itself";
                    return mlir::failure();
                }

                emitError(location) << TSLANG_CODE(20333)
                    << "field " << fieldInfo.id << " can't be found in class '" << classInfo->fullName << "'";
                return mlir::failure();
            }

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, fieldInfo.id);
            // TODO: implemenet conditional
            mlir::Value propertyAccess = mlirGenPropertyAccessExpressionLogic(location, value, false, cl, genContext); 
            if (propertyAccess)
            {
                values.push_back(propertyAccess);
            }
        }

        if (fields.size() != values.size())
        {
            return mlir::failure();
        }        

        SmallVector<::mlir::typescript::FieldInfo> fieldsForTuple;
        fieldsForTuple.append(fields.begin(), fields.end());
        return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fieldsForTuple), values));
    }

    ValueOrLogicalResult MLIRGenImpl::castInterfaceToTuple(mlir::Location location, mlir::Value value, mlir_ts::InterfaceType interfaceType, 
        ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, const GenContext &genContext)
    {
        // (a tuple's elements have no names to find in it)
        if (llvm::any_of(fields, [](auto &field) { return !field.id; }))
        {
            emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to "
                                << to_print(mlir_ts::TupleType::get(builder.getContext(), fields)) << " is not supported";
            return mlir::failure();
        }

        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        assert(interfaceInfo);            

        SmallVector<mlir::Value> values;
        for (auto fieldInfo : fields)
        {
            auto classFieldInfo = interfaceInfo->findField(fieldInfo.id);
            if (!classFieldInfo)
            {
                emitError(location) << TSLANG_CODE(20334)
                    << "field '" << fieldInfo.id << "' can't be found "
                    << "' in interface '" << interfaceInfo->fullName << "'";
                return mlir::failure();
            }                

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, fieldInfo.id);
            // TODO: implemenet conditional
            mlir::Value propertyAccess = mlirGenPropertyAccessExpressionLogic(
                location, value, classFieldInfo->isConditional, cl, genContext); 
            if (propertyAccess)
            {
                // an optional field read is `T | undefined`: as the tuple's field has it (`any` holds undefined)
                if (isa<mlir_ts::AnyType>(fieldInfo.type) && propertyAccess.getType() != fieldInfo.type)
                {
                    CAST(propertyAccess, location, fieldInfo.type, propertyAccess, genContext);
                }

                values.push_back(propertyAccess);
            }
        }

        if (fields.size() != values.size())
        {
            return mlir::failure();
        }          

        SmallVector<::mlir::typescript::FieldInfo> fieldsForTuple;
        fieldsForTuple.append(fields.begin(), fields.end());
        return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fieldsForTuple), values));
    }

    ValueOrLogicalResult MLIRGenImpl::cast(mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext, bool disableStrictNullCheck)
    {
        if (!type)
        {
            return mlir::failure();
        }

        if (type == value.getType())
        {
            return value;
        }

        auto valueType = value.getType();

        if (isa<mlir_ts::ClassType>(type) && (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(valueType) || isUntypedObject(valueType)))
        {
            noteIntegerInstancesReadAs(type);
        }

        // -mm=own: an `object` is its bare pointer, and where the fields of an interface are in it is not known. One that may
        // be null was taken for the interface value itself (#3119)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            auto presentOf = [&](mlir::Type maybeMissing) {
                auto present = mth.stripOptionalType(maybeMissing);
                if (auto unionType = dyn_cast<mlir_ts::UnionType>(present))
                {
                    llvm::SmallVector<mlir::Type> members(llvm::make_filter_range(unionType.getTypes(), [](mlir::Type member) {
                        return !isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member); }));
                    return members.size() == 1 ? members.front() : present;
                }

                return present;
            };

            auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(presentOf(type));
            if (interfaceType && isUntypedObject(presentOf(valueType)))
            {
                emitError(location) << TSLANG_CODE(20910) << "an 'object' can't be read as the interface '"
                                    << interfaceType.getName().getValue() << "' under -mm=own: what it was made as is not known there. "
                                    "Read it as an object type (`as { a: string }`), or declare it as the interface";
                return mlir::failure();
            }
        }

        // `o as { a: string }` of an `o: object`: read out of the box it is, as out of an `any`. The box was taken for the
        // object itself (#3105)
        if (auto orNull = isBoxedObjectOrNull(valueType); (isBoxedObject(valueType) || orNull) && !isBoxedObject(type)
            && isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType, mlir_ts::UnionType,
                   mlir_ts::HybridFunctionType>(type)
            && !(isa<mlir_ts::UnionType>(type) && llvm::any_of(mlir::cast<mlir_ts::UnionType>(type).getTypes(), isUntypedObject)))
        {
            // (a null of an `object | null` is the null pointer: a box of null)
            auto boxed = orNull ? cast(location, getAnyType(), value, genContext, disableStrictNullCheck)
                                : ValueOrLogicalResult(V(builder.create<mlir_ts::CastOp>(location, getAnyType(), value)));
            EXIT_IF_FAILED_OR_NO_VALUE(boxed)
            return cast(location, type, V(boxed), genContext, disableStrictNullCheck);
        }

        // `s[i]` past the end given to an `any` or a `string | undefined` is undefined there (#2699)
        if (mayBeMissingCharacter(value))
        {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(type);
            if (optionalType && isa<mlir_ts::CharType>(optionalType.getElementType()))
            {
                return V(builder.create<mlir_ts::OptionalValueOp>(
                    location, type, value, isMissingCharacter(location, value, SyntaxKind::ExclamationEqualsEqualsToken)));
            }

            // (`${s[i]}`: its text)
            if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) || optionalType || (inTextConversion && isa<mlir_ts::StringType>(type))
                || (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::UndefinedType>(member); })))
            {
                return cast(location, type, characterOrUndefined(location, value), genContext, disableStrictNullCheck);
            }
        }

        // `(a % b)` where an integer is wanted (an index, an operand of `|`, a variable of ints): the integer remainder, not
        // a number made of it and read back (#2698). By zero it is 0, as NaN is there
        if (auto remainder = value.getDefiningOp<mlir_ts::ArithmeticBinaryOp>();
            remainder && isa<mlir::IntegerType, mlir::IndexType>(type) && isa<mlir_ts::NumberType>(valueType)
            && (SyntaxKind)remainder.getOpCode() == SyntaxKind::PercentToken
            && isa<mlir::IntegerType>(remainder.getOperand1().getType()))
        {
            auto whole = builder.create<mlir_ts::ArithmeticBinaryOp>(location, remainder.getOperand1().getType(), remainder.getOpCodeAttr(),
                                                                     remainder.getOperand1(), remainder.getOperand2());
            return cast(location, type, V(whole), genContext, disableStrictNullCheck);
        }

        // a tuple's element that is the alias the tuple is in, held in a box (recursiveAliasTupleElement, #2223)
        if (auto body = MLIRTypeHelper::boxedAliasBody(type))
        {
            auto held = cast(location, body, value, genContext, disableStrictNullCheck);
            EXIT_IF_FAILED_OR_NO_VALUE(held)
            // (the box holds a reference of its own, as an array literal does of its elements)
            mlirGenRetainCaptured(location, mlir::ValueRange{V(held)});
            return V(builder.create<mlir_ts::CreateArrayOp>(location, type, mlir::ValueRange{V(held)}));
        }

        if (MLIRTypeHelper::boxedAliasBody(valueType))
        {
            return cast(location, type, MLIRCodeLogic(builder, compileOptions).openAliasBox(location, value), genContext, disableStrictNullCheck);
        }

        // `o as { b: [number, string] }` of an `o` whose `b` is an array: its first elements, as `a as [number, string]` is (#2361)
        if (arraysAssertedAsTuples && isa<mlir_ts::ArrayType>(valueType))
        {
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
                tupleType)
            {
                if (auto asTuple = arrayAssertedAsTuple(location, tupleType, value, genContext))
                {
                    return *asTuple;
                }
            }
        }

        // `this` of a literal whose methods are still being found, given as an interface: its type is all that is asked (#2312)
        if (isa<mlir_ts::InterfaceType>(type) && genContext.allowPartialResolve && llvm::is_contained(literalsBeingMade, valueType))
        {
            return V(builder.create<mlir_ts::UndefOp>(location, type));
        }

        // a literal with arrows beside others like it (`l[0] = { go: s => s }` of an `l = [{ go: s => s + k }, { go: s => k + s }]`): each
        // was a type of its own, by its methods' `this` (#2964)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && !llvm::is_contained(unionType.getTypes(), valueType))
        {
            auto hasLiteralMethod = [&](mlir::Type given) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(given);
                auto tupleType = dyn_cast<mlir_ts::TupleType>(objectType ? objectType.getStorageType() : given);
                return tupleType && llvm::any_of(tupleType.getFields(), [&](auto field) { return isLiteralMethodType(field.type); });
            };
            if (hasLiteralMethod(valueType) && llvm::any_of(unionType.getTypes(), hasLiteralMethod))
            {
                noteLiteralsHoldClosures();
            }
        }

        // a function value where a method is stored, whose `this` is the object (`const y: G = z` of a `z = { next }`,
        // `k.next = next`): called so, it read its arguments one off (#2209)
        if (auto methodType = dyn_cast<mlir_ts::FunctionType>(type); methodType && isa<mlir_ts::HybridFunctionType>(valueType)
            && methodType.getNumInputs() == mlir::cast<mlir_ts::HybridFunctionType>(valueType).getNumInputs() + 1
            && isa<mlir_ts::OpaqueType>(methodType.getInput(0)))
        {
            emitFunctionValueAsMethodError(location, valueType);
            return mlir::failure();
        }

        // (and an array of them, as an array of plain functions. An array of plain functions as one of closures is another array:
        // what is put into that one, `put([one])` of a `put(t: F[])`, was not in the first)
        auto placeType = type;
        auto givenType = valueType;
        while (isa<mlir_ts::ArrayType>(placeType) && isa<mlir_ts::ArrayType>(givenType))
        {
            placeType = mlir::cast<mlir_ts::ArrayType>(placeType).getElementType();
            givenType = mlir::cast<mlir_ts::ArrayType>(givenType).getElementType();
        }

        if (placeType != type && isa<mlir_ts::HybridFunctionType>(placeType) && isa<mlir_ts::FunctionType>(givenType))
        {
            noteClosureInPlace();
        }

        if (isa<mlir_ts::FunctionType>(placeType)
            && (isa<mlir_ts::HybridFunctionType>(givenType)
                || (isa<mlir_ts::BoundFunctionType>(givenType) && isa<mlir_ts::RefType>(mlir::cast<mlir_ts::BoundFunctionType>(givenType).getInput(0)))))
        {
            noteClosureInPlace();
        }

        // a closure as a plain function, which has no room for what it captured: called, it read whatever was passed first
        // as its captures. Every place with a type of its own holds a closure (#2945), and a C function pointer can't
        if (auto boundType = dyn_cast<mlir_ts::BoundFunctionType>(valueType); boundType && isa<mlir_ts::FunctionType>(type)
            && boundType.getNumInputs() == mlir::cast<mlir_ts::FunctionType>(type).getNumInputs() + 1
            && isa<mlir_ts::RefType>(boundType.getInput(0)) && !genContext.allowPartialResolve)
        {
            emitError(location) << TSLANG_CODE(20611) << "a closure or a bound method can't be used as a plain function pointer: "
                                << "the pointer carries no captured variables and no 'this'";
            return mlir::failure();
        }

        // an enum itself, given as a value: an object of its members (#2204)
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::StringType>(type))
        {
            if (auto members = enumAsObject(location, value))
            {
                return cast(location, type, members, genContext, disableStrictNullCheck);
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! cast " << valueType << "\n -> " << type
                                << "\n";);

        // a class object where a number is expected (`+m`, `m * 2` of a class with `valueOf()`): what its valueOf gives,
        // as JavaScript converts it (#1837). It was refused as a cast of the class to a number
        // (a @value class's too)
        if (auto className = classNameOfObject(valueType);
            className && (isa<mlir_ts::NumberType>(type) || isa<mlir::IntegerType, mlir::FloatType>(type)))
        {
            auto classInfo = getClassInfoByFullName(className.getValue());
            // (its [Symbol.toPrimitive] is asked before it: castViaToPrimitive, which gives a number)
            if (classInfo && classInfo->findMethod(SYMBOL_TO_PRIMITIVE))
            {
                if (!isa<mlir_ts::NumberType>(type))
                {
                    CAST_A(number, location, getNumberType(), value, genContext);
                    return cast(location, type, number, genContext, disableStrictNullCheck);
                }
            }
            else if (classInfo && classInfo->findMethod("valueOf"))
            {
                auto result = mlirGenCallThisMethod(location, value, "valueOf", undefined, undefined, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                return cast(location, type, V(result), genContext, disableStrictNullCheck);
            }
        }

        // ...and an object literal's (`+o` of `{ n: 1, valueOf() { return this.n; } }`, #2282: its address was the number)
        if (isa<mlir_ts::NumberType>(type) || isa<mlir::IntegerType, mlir::FloatType>(type))
        {
            if (auto given = mlirGenObjectValueOf(location, value, genContext))
            {
                EXIT_IF_FAILED_OR_NO_VALUE((*given))
                return cast(location, type, V((*given)), genContext, disableStrictNullCheck);
            }
        }

        // a primitive given for its wrapper class (`const n: Number = 1.5`, `function f(): Boolean { return true; }`, or a
        // union holding the class but not the primitive, `string | Boolean`): a new object of the class holding it, as
        // `new Number(1.5)` makes. It was the primitive's bits taken for the object's address (an invalid cast of an f64
        // or an i1 to a pointer), which crashed, or failed the module's verification in a union (#1996)
        if (auto boxed = boxPrimitiveInWrapperClass(location, type, value, genContext))
        {
            return boxed;
        }

        // a match where a `string[]` is expected (#1706)
        if (isMatchObjectOrNull(valueType))
        {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            if (isa<mlir_ts::ArrayType>(type)
                || (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ArrayType>(member); })
                    && llvm::none_of(unionType.getTypes(), [](mlir::Type member) { return isMatchObject(member); })))
            {
                auto arrayValue = mlirGenMatchAsArray(location, value, genContext, true);
                EXIT_IF_FAILED_OR_NO_VALUE(arrayValue)
                return cast(location, type, V(arrayValue), genContext, disableStrictNullCheck);
            }
        }

        // one dictionary given as another whose values are held differently
        if (auto toClassType = dyn_cast<mlir_ts::ClassType>(type); toClassType && isa<mlir_ts::ClassType>(valueType))
        {
            auto toValueType = dictionaryValueTypeOf(toClassType, genContext);
            auto fromValueType = toValueType ? dictionaryValueTypeOf(valueType, genContext) : mlir::Type();
            if (fromValueType && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(toValueType)
                && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(fromValueType)
                && isHeldDifferently(location, toValueType, fromValueType))
            {
                return castDictionaryHeldDifferently(location, toClassType, value, genContext);
            }
        }

        // `const parts: string[] = m.slice(1)`: TypeScript types a match's elements as strings, and one that took no part
        // in the match is undefined (#2125). A new array, with "" for it: a `string[]` holds no undefined
        if (auto fromArrayType = dyn_cast<mlir_ts::ArrayType>(valueType))
        {
            auto toArrayType = dyn_cast<mlir_ts::ArrayType>(type);
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(fromArrayType.getElementType());
            if (toArrayType && isa<mlir_ts::StringType>(toArrayType.getElementType())
                && optionalType && isa<mlir_ts::StringType>(optionalType.getElementType()))
            {
                return callInspectHelper(location, "optional_texts_as_texts",
                    "function __optional_texts_as_texts<TTexts>(__a: TTexts): string[] {\n"
                    "    const __r: string[] = [];\n"
                    "    for (let __i = 0; __i < __a.length; __i++) __r.push(__a[__i] ?? \"\");\n"
                    "    return __r;\n"
                    "}\n", {value}, genContext);
            }
        }

        // `Object.entries({ a: 1 })` given for a `[string, number][]`: a new array of its pairs, as an `int[]` given for a
        // `number[]` is (#3106)
        if (auto fromArrayType = dyn_cast<mlir_ts::ArrayType>(valueType), toArrayType = dyn_cast<mlir_ts::ArrayType>(type);
            fromArrayType && toArrayType && fromArrayType != toArrayType && isa<mlir_ts::TupleType>(fromArrayType.getElementType())
            && integersAsNumbers(fromArrayType.getElementType()) == toArrayType.getElementType())
        {
            return elementsAs(location, value, toArrayType.getElementType(), genContext);
        }

        // Under -mm=own a global's initializer given the object of another global that may be assigned again (a `var`,
        // a `let`, an export's: `var c: A.Counter = <A.Counter>A.counterObj`) takes a copy of it: two globals cannot both
        // own the object, and own cannot prove the other outlives it (USER RULING 2026-12-12: own copies where a second
        // holder would be needed, as before object-literal references, with the warning). A `const`'s is immortal
        if (auto copied = copyOtherGlobalsObjectUnderOwn(location, type, value, genContext))
        {
            value = copied;
            valueType = value.getType();
            if (type == valueType)
            {
                return value;
            }
        }

        // a character of a string held in an `any` is a string there, as TypeScript says (`const o: any = s[0]; o == "a"`):
        // boxed as a char it was equal to no string (#1558)
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) && mth.characterAsString(valueType) != valueType)
        {
            auto asString = cast(location, mth.characterAsString(valueType), value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(asString)
            return cast(location, type, V(asString), genContext, disableStrictNullCheck);
        }

        // and in a union with a string in it and no character: `let u: string | number = s[0]` (#2461)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && mth.characterAsString(valueType) != valueType
            && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::StringType>(member); })
            && llvm::none_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::CharType>(member); }))
        {
            auto asString = cast(location, mth.characterAsString(valueType), value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(asString)
            return cast(location, type, V(asString), genContext, disableStrictNullCheck);
        }

        // `const ch: char = 'a'`: a literal of one character is that character (#1574: the low byte of the text's address
        // was taken). Any other string is no character - s[0] is.
        auto unionOfChar = dyn_cast<mlir_ts::UnionType>(type);
        auto takesChar = isa<mlir_ts::CharType>(type)
            || (unionOfChar && llvm::any_of(unionOfChar.getTypes(), [](mlir::Type member) { return isa<mlir_ts::CharType>(member); })
                && llvm::none_of(unionOfChar.getTypes(), [&](mlir::Type member) { return isa<mlir_ts::StringType>(mth.stripLiteralType(member)); }));
        auto firstCharacterOf = [&](mlir::Value text) -> mlir::Value {
            auto charType = mlir_ts::CharType::get(builder.getContext());
            auto first = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(0));
            auto elementRef = builder.create<mlir_ts::ElementRefOp>(location, mlir_ts::RefType::get(charType), text, first);
            return builder.create<mlir_ts::LoadOp>(location, charType, elementRef);
        };
        // (an `any` given a character holds it as a string: read back, it is that string's first)
        if (isa<mlir_ts::CharType>(type) && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(valueType))
        {
            auto text = cast(location, getStringType(), value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(text)
            return firstCharacterOf(V(text));
        }

        if (takesChar && isa<mlir_ts::StringType>(mth.stripLiteralType(valueType)))
        {
            auto charType = mlir_ts::CharType::get(builder.getContext());
            auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
            auto text = constantOp ? dyn_cast<mlir::StringAttr>(constantOp.getValue()) : mlir::StringAttr();
            mlir::Value character;
            if (text && text.getValue().size() == 1)
            {
                auto code = builder.create<mlir_ts::ConstantOp>(location, builder.getI8Type(),
                                                                builder.getI8IntegerAttr(text.getValue().front()));
                character = builder.create<mlir_ts::CastOp>(location, charType, code);
            }
            else if (!text && isInHelperSource(location, genContext))
            {
                character = firstCharacterOf(value);
            }
            else
            {
                emitError(location) << TSLANG_CODE(20335) << "type '" << to_print(valueType) << "' is not assignable to type '" << to_print(type)
                                    << "': a character of a string is s[0]";
                return mlir::failure();
            }

            return cast(location, type, character, genContext, disableStrictNullCheck);
        }

        // `const m: { [n: number]: string } = ["a"]`: an array is no dictionary (taken for one, the program crashed)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type);
            classType && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(valueType) && dictionaryClassInfoOf(classType, genContext))
        {
            emitError(location) << TSLANG_CODE(20336) << "an array can't be given for an object of any keys ('" << to_print(type)
                                << "'): declare it as an array, or give an object";
            return mlir::failure();
        }

        // a GpuArray (docs/gpu.md) is the GPU's: it is no array of the CPU's, nor anything else but a GpuArray of
        // its own elements (an optional of one, or a union with one, keeps it as it is; as a condition it is whether
        // there is one, #1658)
        if (isa<mlir_ts::GpuArrayType>(valueType) &&
            !isa<mlir_ts::OptionalType, mlir_ts::UnionType, mlir_ts::BooleanType>(type))
        {
            emitError(location) << TSLANG_CODE(20337) << "a '" << to_print(valueType) << "' lives on the GPU and can't be given for '"
                                << to_print(type) << "': gpuLaunch a kernel with it, or gpuRead it into an array";
            return mlir::failure();
        }

        if (isa<mlir_ts::GpuArrayType>(type) &&
            !isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::OptionalType, mlir_ts::UnionType>(valueType))
        {
            emitError(location) << TSLANG_CODE(20338) << "a '" << to_print(valueType) << "' can't be given for '" << to_print(type)
                                << "': gpuArray(...) makes one";
            return mlir::failure();
        }

        // an NpuArray (docs/npu.md): the same
        if (isa<mlir_ts::NpuArrayType>(valueType) &&
            !isa<mlir_ts::OptionalType, mlir_ts::UnionType, mlir_ts::BooleanType>(type))
        {
            emitError(location) << TSLANG_CODE(20339) << "an 'NpuArray' lives on the NPU and can't be given for '" << to_print(type)
                                << "': npuRun, npuMatMul and npuLaunch take it, and npuRead reads it into an array";
            return mlir::failure();
        }

        if (isa<mlir_ts::NpuArrayType>(type) &&
            !isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::OptionalType, mlir_ts::UnionType>(valueType))
        {
            emitError(location) << TSLANG_CODE(20340) << "a '" << to_print(valueType)
                                << "' can't be given for 'NpuArray': npuArray(...) makes one";
            return mlir::failure();
        }

        // a class given for a constructor type (`new (s: number) => Shape`): a function that makes one (#1195)
        if (auto constructType = dyn_cast<mlir_ts::ConstructFunctionType>(type))
        {
            if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                return mlirGenConstructorFactory(location, mlir::cast<mlir_ts::ClassType>(classRefOp.getType()), constructType,
                                                 genContext);
            }

            // no value of one (`<T>undefined`, what a dictionary leaves in a place it frees): no function
            if (isa<mlir_ts::UndefinedType, mlir_ts::NullType>(valueType))
            {
                auto funcType = getFunctionType(constructType.getInputs(), constructType.getResults(), constructType.isVarArg());
                auto noFunction = cast(location, funcType, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(noFunction)
                return V(builder.create<mlir_ts::CastOp>(location, constructType, V(noFunction)));
            }
        }

        // any other value of a constructor type (`new (...args: any[]) => A`) has no run-time value: a class given to
        // one was a bare class reference with nothing to lower to ("failed to legalize operation 'ts.ClassRef'")
        if (isa<mlir_ts::ConstructFunctionType>(type))
        {
            // (the value of a class that holds locals: 'typeof C' has no place for them either, #2364)
            if (auto classType = dyn_cast<mlir_ts::ClassType>(valueType))
            {
                if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()); classInfo && classInfo->holdsCaptures())
                {
                    return mlirGenConstructorFactory(location, classType, mlir::cast<mlir_ts::ConstructFunctionType>(type), genContext);
                }
            }

            emitError(location) << TSLANG_CODE(20341) << "a value of the constructor type '" << to_print(type)
                                << "' is not supported: use the class's type, 'typeof C'";
            return mlir::failure();
        }

        // ...nor has a namespace's type (`var m: typeof moduleA = i` of an `import moduleA = require("./m")`): the
        // cast of another value to it crashed the lowering (TSLANG 191)
        if (isa<mlir_ts::NamespaceType>(type) && !isa<mlir_ts::NamespaceType>(valueType))
        {
            emitError(location) << TSLANG_CODE(20342) << "a value of type '" << to_print(valueType) << "' can't be given for '" << to_print(type)
                                << "': a namespace has no run-time value";
            return mlir::failure();
        }

        // ...nor is a namespace, or a module imported as one (`f(foo)` of an `import * as foo`), a value to give: it
        // failed in the lowering ("failed to legalize operation 'ts.NamespaceRef'", TSLANG 191)
        if (isa<mlir_ts::NamespaceType>(valueType) && !isa<mlir_ts::NamespaceType>(type))
        {
            emitError(location) << TSLANG_CODE(20343) << "the namespace '" << to_print(valueType) << "' is not a value and can't be given for '"
                                << to_print(type) << "'; give one of its members";
            return mlir::failure();
        }

        // an object given for an object type of other fields (object-literal references): the same object when the
        // type's fields are a leading prefix of the object's, of the same types (`{ x; y }` for `{ x }`) - its block read
        // through the shorter layout, as JavaScript shares the object. Any other layout (`{ y; x }` for `{ x }`, a
        // literal's method for a function field) is a copy of the fields the type names, in an object of their own
        // (USER RULING 12-11): the caller does not see a write through it, so it is said, as an interface's clone is
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            auto valueObjectType = dyn_cast<mlir_ts::ObjectType>(valueType);
            auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
            auto valueStorageTuple = valueObjectType
                ? dyn_cast_or_null<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(valueObjectType.getStorageType()))
                : mlir_ts::TupleType();
            if (storageTuple && valueStorageTuple && storageTuple != valueStorageTuple)
            {
                auto fields = storageTuple.getFields();
                auto valueFields = valueStorageTuple.getFields();
                // a method field (`len(): number`) is the same whatever its `this` type: the literal's own
                // (`this` its object) or the type's (opaque) - a pointer to the object either way (#1257)
                // (`(): void` and a method that returns nothing are one)
                auto sameResults = [](mlir::TypeRange results, mlir::TypeRange valueResults) {
                    auto isVoid = [](mlir::TypeRange types) {
                        return types.empty() || (types.size() == 1 && isa<mlir_ts::VoidType>(types.front()));
                    };
                    return results == valueResults || (isVoid(results) && isVoid(valueResults));
                };
                auto sameMethodButThis = [&](mlir::Type type, mlir::Type valueType) {
                    auto funcType = dyn_cast<mlir_ts::FunctionType>(type);
                    auto valueFuncType = dyn_cast<mlir_ts::FunctionType>(valueType);
                    if (!funcType || !valueFuncType || funcType.getNumInputs() == 0
                        || funcType.getNumInputs() != valueFuncType.getNumInputs()
                        || !sameResults(funcType.getResults(), valueFuncType.getResults())
                        || funcType.isVarArg() != valueFuncType.isVarArg())
                    {
                        return false;
                    }

                    // (the type's method takes an opaque `this`, the literal's its own object: a first parameter of an
                    // object type, `(o: { a: number }) => o.a`, is not a `this`)
                    auto valueThis = dyn_cast<mlir_ts::ObjectType>(valueFuncType.getInput(0));
                    // (or, in the type of another literal, `typeof w`, that literal: #2202)
                    auto typeThis = dyn_cast<mlir_ts::ObjectType>(funcType.getInput(0));
                    return (isa<mlir_ts::OpaqueType>(funcType.getInput(0))
                            || (typeThis && isa<mlir_ts::ObjectStorageType>(typeThis.getStorageType()))) && valueThis
                           && isa<mlir_ts::ObjectStorageType>(valueThis.getStorageType())
                           && funcType.getInputs().drop_front() == valueFuncType.getInputs().drop_front();
                };
                auto isPrefix = fields.size() <= valueFields.size()
                    && llvm::all_of(llvm::seq<size_t>(0, fields.size()), [&](size_t index) {
                           return fields[index].id == valueFields[index].id
                                  && (fields[index].type == valueFields[index].type
                                      || sameMethodButThis(fields[index].type, valueFields[index].type));
                       });
                if (isPrefix)
                {
                    return V(builder.create<mlir_ts::CastOp>(location, type, value));
                }

                if (auto made = objectOfFunctionValues(location, value, mlir::cast<mlir_ts::ObjectType>(type), genContext))
                {
                    return *made;
                }

                // (not for a literal boxed right here, `ps.push({ x: 1, bump() {...} })` of a type whose `bump` is a function
                // field: nothing else holds it to see a change through either)
                auto castOp = value.getDefiningOp<mlir_ts::CastOp>();
                auto freshLiteral = castOp && castOp->getOperand(0).getDefiningOp<mlir_ts::NewOp>() && value.hasOneUse();
                // (nor for the object an `any` holds, read as its number fields: castAnyToObjectOfTuple's copy out of the box)
                auto readOutOfAny = castOp && isa<mlir_ts::AnyType>(castOp->getOperand(0).getType());
                if (!freshLiteral && !readOutOfAny)
                {
                    emitWarning(location) << TSLANG_CODE(20344) << "" << "Cloned object is used: the fields of '" << to_print(valueType)
                                              << "' are copied into a new '" << to_print(type)
                                              << "', and a change through either is not seen through the other";
                }
                CAST_A(tupleValue, location, storageTuple, value, genContext);
                // (under -mm=own the copy's tuple made of its fields - `{ x: adapter }` - is made as a literal is: a
                // ts.CreateTuple of an owned value read into the block was a second reference of the value)
                mlir::Value fieldsValue = V(tupleValue);
                if (compileOptions.memoryModel == MemoryModelOwn && !ownGlobalBoxTakesFields())
                {
                    if (auto createTupleOp = fieldsValue.getDefiningOp<mlir_ts::CreateTupleOp>(); createTupleOp && fieldsValue.use_empty())
                    {
                        SmallVector<mlir::Value> fields(createTupleOp.getOperands().begin(), createTupleOp.getOperands().end());
                        fieldsValue = ownTupleOfFields(location, storageTuple, fields);
                        createTupleOp->erase();
                    }
                }

                // (in a global's initializer under -mm=own the copy is a temporary of the call it is given to - `const kept =
                // call(wrap(f), 1)` - a block on the stack that borrows its fields: what each was made of gives it back
                // after the call, OwnershipSignaturePass's isGivenOnlyToCalls)
                if (compileOptions.memoryModel == MemoryModelOwn && ownGlobalBoxTakesFields())
                {
                    auto stackBox = builder.create<mlir_ts::NewOp>(location, mlir_ts::ValueRefType::get(storageTuple),
                                                                   builder.getBoolAttr(true));
                    builder.create<mlir_ts::StoreOp>(location, fieldsValue, stackBox);
                    return V(builder.create<mlir_ts::CastOp>(location, mlir_ts::ObjectType::get(storageTuple), stackBox));
                }

                return V(boxTupleAsObject(location, fieldsValue));
            }
        }

        // a tuple given for an object type (object-literal references): its fields, as the type's tuple, in a block of
        // their own - the object every alias of it shares (a bare cast read the tuple's fields as a pointer)
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type); objectType
            && isa<mlir_ts::TupleType>(objectType.getStorageType()) && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(valueType))
        {
            if (auto made = objectOfFunctionValues(location, value, objectType, genContext))
            {
                return *made;
            }

            CAST_A(tupleValue, location, objectType.getStorageType(), value, genContext);
            // -mm=own: a @value's fields (`const tl: { start: Vec } = mk(...)`) given to the block as a literal's are, field
            // by field, so the block is a borrowing record of what the value borrows (spec 32); a whole tuple stored
            // into it was a second reference of the value
            mlir::Value fieldsValue = V(tupleValue);
            auto fromValue = fieldsValue.getDefiningOp<mlir_ts::CastOp>();
            if (compileOptions.memoryModel == MemoryModelOwn && !ownGlobalBoxTakesFields() && fromValue &&
                isa<mlir_ts::ValueType>(fromValue.getIn().getType()))
            {
                auto storage = mlir::cast<mlir_ts::TupleType>(objectType.getStorageType());
                SmallVector<mlir::Value> fields;
                for (auto index : llvm::seq<unsigned>(0, storage.size()))
                {
                    fields.push_back(builder.create<mlir_ts::ExtractPropertyOp>(
                        location, storage.getType(index), fieldsValue, builder.getDenseI64ArrayAttr({(int64_t)index})));
                }

                fieldsValue = ownTupleOfFields(location, storage, fields);
            }

            auto objectValue = boxTupleAsObject(location, fieldsValue);
            if (objectValue.getType() != type)
            {
                return V(builder.create<mlir_ts::CastOp>(location, type, objectValue));
            }

            return objectValue;
        }

        // In every model but -mm=own an `object` is an `any` box (USER RULING 2026-11-23 for rc; gc and none follow it so
        // that `object` reads the same everywhere): under rc its release then frees what the box
        // holds by the box's tag, a class object with its fields. A bare `object` said nothing of what it pointed
        // at, and a class object whose last reference was one was freed without its fields (165). `any` and
        // `unknown` are that box already, both ways; null and undefined stay a null pointer.
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            auto isObjectOfAny = [](mlir::Type t) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(t);
                return objectType && isa<mlir_ts::AnyType>(objectType.getStorageType());
            };

            if ((isObjectOfAny(type) && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(valueType))
                || (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) && isObjectOfAny(valueType)))
            {
                return V(builder.create<mlir_ts::CastOp>(location, type, value));
            }

            if (isObjectOfAny(type) && !isObjectOfAny(valueType)
                && !isa<mlir_ts::NullType, mlir_ts::UndefinedType>(valueType))
            {
                CAST_A(boxed, location, getAnyType(), value, genContext);
                auto objectValue = builder.create<mlir_ts::CastOp>(location, type, boxed);
                // the box is fresh: the `object` carries its reference to whoever takes it
                if (auto *boxOp = boxed.getDefiningOp(); boxOp && boxOp->hasAttr(OWNED_RESULT_ATTR_NAME)
                    && !boxOp->hasAttr(OWNED_RESULT_CONSUMED_ATTR_NAME))
                {
                    boxOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                    objectValue->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }

                return V(objectValue);
            }
        }

        // `object | null` is that box or a null pointer: what is given to one is boxed first, unless it is null. The object
        // itself was put in its place, and read as a box (#2641)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && isBoxedObjectOrNull(type)
            && !isBoxedObjectOrNull(valueType) && !isBoxedObject(valueType)
            && !isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::OptionalType>(valueType))
        {
            auto valueUnion = dyn_cast<mlir_ts::UnionType>(valueType);
            if (valueUnion && llvm::any_of(valueUnion.getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); }))
            {
                return callInspectHelper(location, "object_or_null",
                    "function __object_or_null<TObjectOrNull>(__v: TObjectOrNull): object | null {\n"
                    "    if (__v === null) return null;\n"
                    "    const __object: object = __v!;\n"
                    "    return __object;\n"
                    "}\n",
                    value, genContext);
            }

            for (auto member : unionType.getTypes())
            {
                if (isBoxedObject(member))
                {
                    CAST_A(objectValue, location, member, value, genContext);
                    return cast(location, type, objectValue, genContext, disableStrictNullCheck);
                }
            }
        }

        // ...and one given to a union with one function type in it is that one (`new N(n => n * 2)` of `(v: Fn | string)`, #2283)
        if (isa<mlir_ts::UnionType>(type) && mth.isAnyFunctionType(valueType) && isGenericFunctionReference(value))
        {
            if (auto functionType = functionTypeOfUnion(type))
            {
                CAST_A(function, location, functionType, value, genContext);
                return cast(location, type, function, genContext, disableStrictNullCheck);
            }
        }

        // a generic function given as `any` (`g(r => r)` with `g(a: any)`): nothing gives its untyped
        // parameters types, so they are `any` (TSLANG 106); boxed generic, the box held the address of a
        // function never made ('llvm.mlir.addressof' op must reference a global)
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) && isGenericFunctionReference(value))
        {
            auto instantiated = instantiateGenericFunctionWithAny(location, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(instantiated)
            // a new value when the instance captures, else the reference retyped in place
            if (V(instantiated) != value || V(instantiated).getType() != valueType)
            {
                return cast(location, type, V(instantiated), genContext, disableStrictNullCheck);
            }
        }

        // a `never` is every type (`return assertNever(x)`, `const n: number = fail()`): the code that has
        // one is never reached, so whatever it is converted to is only a placeholder for that type - zero, the null
        // pointer, which is also what `null!` (a `never` TypeScript lets code reach) holds in JavaScript
        if (isa<mlir_ts::NeverType>(valueType))
        {
            return V(builder.create<mlir_ts::DefaultOp>(location, type));
        }

        // `any | undefined` (an optional `any` field, `{ baz?: any }`) is the `any` it holds, or undefined boxed:
        // boxed whole it had no `typeof` name, and lowering made a box with no tag. So is any other optional
        // (`b?: string` given to an `any`, TSLANG 186): the value it holds boxed, or undefined - boxed whole, one
        // holding nothing was a string with no text, which crashed where it was read
        // (the `object` of a `Named | object` is such a box already: boxed once more with the others, its keys were not known)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(valueType); unionType && isa<mlir_ts::AnyType>(type) && !boxesBesidesObject)
        {
            auto objectMember = llvm::find_if(unionType.getTypes(), [&](mlir::Type member) { return isBoxedObject(member); });
            mlir::Type baseType;
            auto needsTag = mth.isUnionTypeNeedsTag(location, unionType, baseType);
            // (and `object | null`, which has no tag: the box, or a null pointer)
            if (objectMember != unionType.getTypes().end() && !needsTag && baseType == *objectMember)
            {
                CAST_A(isSet, location, getBooleanType(), value, genContext);
                return conditionalValue(location, isSet,
                    [&]() -> ValueOrLogicalResult {
                        return cast(location, type, builder.create<mlir_ts::GetValueFromUnionOp>(location, baseType, value), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        return cast(location, type, builder.create<mlir_ts::NullOp>(location, getNullType()), genContext);
                    });
            }

            if (objectMember != unionType.getTypes().end() && needsTag)
            {
                auto objectType = *objectMember;
                auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), value);
                auto name = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(TypeOfOpHelper(builder).typeOfAsString(objectType)));
                auto isObject = builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), tag, name,
                                                                         builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
                return conditionalValue(location, isObject,
                    [&]() -> ValueOrLogicalResult {
                        return cast(location, type, builder.create<mlir_ts::GetValueFromUnionOp>(location, objectType, value), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        MLIRValueGuard<bool> besidesGuard(boxesBesidesObject);
                        boxesBesidesObject = true;
                        return cast(location, type, value, genContext);
                    });
            }
        }

        if (isa<mlir_ts::AnyType>(type))
        {
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(valueType))
            {
                auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
                auto ifOp = builder.create<mlir_ts::IfOp>(location, type, hasValue, true);

                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                mlir::Value held = builder.create<mlir_ts::ValueOp>(location, optType.getElementType(), value);
                if (!isa<mlir_ts::AnyType>(held.getType()))
                {
                    CAST(held, location, type, held, genContext);
                }

                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{held});

                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                auto undefinedValue = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
                CAST_A(boxedUndefined, location, type, undefinedValue, genContext);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{boxedUndefined});

                builder.setInsertionPointAfter(ifOp);
                return V(ifOp.getResult(0));
            }
        }

        // `null | undefined` (an optional of null) as text: "null" or "undefined". Its value cast to a string was a null
        // cast to one, which strict null checks refuse (`"" + a`, `[null, undefined].join()`, #2080)
        if (isa<mlir_ts::StringType>(type))
        {
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(valueType); optType && isa<mlir_ts::NullType>(optType.getElementType()))
            {
                auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
                auto ifOp = builder.create<mlir_ts::IfOp>(location, getStringType(), hasValue, true);
                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                auto nullText = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(NULL_NAME));
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{nullText});
                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                auto undefinedText = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(UNDEFINED_NAME));
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{undefinedText});
                builder.setInsertionPointAfter(ifOp);
                return V(ifOp.getResult(0));
            }
        }

        // `String(k)` of a symbol known here is its text, `Symbol(d)`: what is read of it (`.length`) is
        // that text's, not the name the symbol is known by
        if (isa<mlir_ts::StringType>(type) && isa<mlir_ts::SymbolType>(mth.stripLiteralType(valueType)))
        {
            if (auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>())
            {
                if (auto name = dyn_cast<mlir::StringAttr>(constantOp.getValue()))
                {
                    return mlirGenStringValue(location, MLIRHelper::symbolText(name.getValue()));
                }
            }
        }

        // the default library's `Array<T>` (`new Array<string>("a")`, a parameter `ReadonlyArray<T>` given one)
        // where an array is expected: the array it holds, its `data`. It was cast as a pointer, which the
        // lowering refused with no place in the source to say where.
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            // `{}` given as an array (`f({}, 1)` for a `TemplateStringsArray`): an object of no fields is an
            // empty array, not a pointer to nothing
            auto emptyTuple = [](mlir::Type t) {
                if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(t))
                {
                    return constTupleType.size() == 0;
                }

                if (auto tupleType = dyn_cast<mlir_ts::TupleType>(t))
                {
                    return tupleType.size() == 0;
                }

                return false;
            };

            if (emptyTuple(valueType))
            {
                return V(builder.create<mlir_ts::CreateArrayOp>(location, arrayType, mlir::ValueRange{}));
            }

            if (auto arrayClassType = dyn_cast<mlir_ts::ClassType>(valueType);
                arrayClassType && arrayClassType.getName().getValue().starts_with("Array<"))
            {
                auto storageType = mlir::cast<mlir_ts::ClassStorageType>(arrayClassType.getStorageType());
                auto dataIndex = storageType.getIndex(MLIRHelper::TupleFieldName("data", builder.getContext()));
                if (dataIndex >= 0 && isa<mlir_ts::ArrayType>(storageType.getFieldInfo(dataIndex).type))
                {
                    // read as the class reads it: `data` is protected
                    GenContext classGenContext(genContext);
                    classGenContext.thisClassType = arrayClassType;
                    auto data = mlirGenPropertyAccessExpression(location, value, "data", false, classGenContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(data)
                    return cast(location, type, V(data), genContext, disableStrictNullCheck);
                }
            }
        }

        // ...and an array where the default library's `Array<T>` is expected (`const a: Array<string> = ["x"]`):
        // an `Array<T>` holding it. The array was cast as a pointer to the class, which crashed at run time.
        if (auto arrayClassType = dyn_cast<mlir_ts::ClassType>(type);
            arrayClassType && arrayClassType.getName().getValue().starts_with("Array<")
            && (isa<mlir_ts::ArrayType>(valueType) || isa<mlir_ts::ConstArrayType>(valueType)))
        {
            auto storageType = mlir::cast<mlir_ts::ClassStorageType>(arrayClassType.getStorageType());
            auto dataIndex = storageType.getIndex(MLIRHelper::TupleFieldName("data", builder.getContext()));
            if (dataIndex >= 0 && isa<mlir_ts::ArrayType>(storageType.getFieldInfo(dataIndex).type))
            {
                auto dataField = storageType.getFieldInfo(dataIndex);
                CAST_A(data, location, dataField.type, value, genContext);
                GenContext classGenContext(genContext);
                classGenContext.thisClassType = arrayClassType;
                SmallVector<mlir_ts::FieldInfo> fields{dataField};
                SmallVector<mlir::Value> values{data};
                return NewClassInstanceWithSettingFields(location, arrayClassType, fields, values, classGenContext);
            }
        }

        // a class given where its value is expected (`make(B)` for `c: typeof A`), or the value of a class
        // where a base class's is: B's value is A's when B extends A
        if (auto classValueType = dyn_cast<mlir_ts::ClassValueType>(type))
        {
            return castToClassValue(location, classValueType, value, genContext);
        }

        // `[undefined, ""] as [never, string]`: a value of type `never` does not exist, and one made of
        // another (lowered as an LLVM `void`) crashed the lowering, or failed it where it was stored
        if (isa<mlir_ts::NeverType>(type) && !isa<mlir_ts::NeverType>(valueType))
        {
            emitError(location) << TSLANG_CODE(20345) << "a value of type '" << to_print(valueType) << "' can't be converted to 'never'";
            return mlir::failure();
        }

        // a class boxed as `any` / `unknown` / `Object` (`let a: any = C`, `token === C`): its value, which
        // compares by the class it names; a bare class reference has nothing to lower to
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::ObjectType>(type) && value.getDefiningOp<mlir_ts::ClassRefOp>()
            && !getValueClassInfo(valueType))
        {
            CAST_A(classValue, location, mlir_ts::ClassValueType::get(valueType), value, genContext);
            return cast(location, type, classValue, genContext, disableStrictNullCheck);
        }

        // a class value as a condition (`if (k)`): it always names a class, so it is true; with `| null` or
        // `| undefined`, true when it holds one. It was an invalid cast of its four pointers to a boolean,
        // and of a union of them "not supported"
        if (isa<mlir_ts::BooleanType>(type))
        {
            auto isClassValueMember = [](mlir::Type member) {
                return isa<mlir_ts::ClassValueType, mlir_ts::NullType, mlir_ts::UndefinedType>(member);
            };
            auto unionType = dyn_cast<mlir_ts::UnionType>(valueType);
            auto optType = dyn_cast<mlir_ts::OptionalType>(valueType);
            auto optUnion = optType ? dyn_cast<mlir_ts::UnionType>(optType.getElementType()) : mlir_ts::UnionType();
            if (isa<mlir_ts::ClassValueType>(valueType)
                || (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ClassValueType>(member); })
                    && llvm::all_of(unionType.getTypes(), isClassValueMember))
                || (optType && (isa<mlir_ts::ClassValueType>(optType.getElementType())
                                || (optUnion && llvm::all_of(optUnion.getTypes(), isClassValueMember)))))
            {
                if (optType)
                {
                    return V(builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value));
                }

                if (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                        return isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member);
                    }))
                {
                    auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                    return mlirGenBinaryValues(location, SyntaxKind::ExclamationEqualsToken, value, nullValue, genContext);
                }

                return V(builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(true)));
            }
        }

        // ...and a class given where a union holding class values is expected (`make(B)` for
        // `c: typeof A | typeof B`): the value of the member it is, else of one it extends
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                auto classInfo = getClassInfoByFullName(classRefOp.getType().getName().getValue());
                std::function<bool(ClassInfo::TypePtr, mlir::Type)> isOrExtends = [&](ClassInfo::TypePtr info, mlir::Type classType) {
                    return info->classType == classType
                        || llvm::any_of(info->baseClasses, [&](ClassInfo::TypePtr base) { return isOrExtends(base, classType); });
                };

                mlir_ts::ClassValueType memberType;
                for (auto member : unionType.getTypes())
                {
                    auto memberClassValueType = dyn_cast<mlir_ts::ClassValueType>(member);
                    if (!memberClassValueType || !classInfo)
                    {
                        continue;
                    }

                    if (memberClassValueType.getClassType() == classRefOp.getType())
                    {
                        memberType = memberClassValueType;
                        break;
                    }

                    if (!memberType && isOrExtends(classInfo, memberClassValueType.getClassType()))
                    {
                        memberType = memberClassValueType;
                    }
                }

                if (memberType)
                {
                    CAST_A(classValue, location, memberType, value, genContext);
                    return cast(location, type, classValue, genContext, disableStrictNullCheck);
                }
            }
        }

        // A @value class is nominal. Its value seen as `any`, `unknown`, `Object` or an ordinary
        // interface would be a boxed copy that has lost its class (no vtable to call its methods by);
        // seen as another @value type, a value of a class it is not. With null or undefined it is
        // itself (`V | null`), and so in a union of @value types.
        if (auto valueClassInfo = getValueClassInfo(valueType))
        {
            auto isValueMember = [](mlir::Type memberType) {
                return isa<mlir_ts::ValueType, mlir_ts::NullType, mlir_ts::UndefinedType>(memberType);
            };

            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::ObjectType, mlir_ts::InterfaceType, mlir_ts::ValueType>(type)
                || (unionType && !llvm::all_of(unionType.getTypes(), isValueMember)))
            {
                emitError(location) << TSLANG_CODE(20346) << "the @" VALUE_DECORATOR " class '" << valueClassInfo->name << "' cannot be converted to '"
                                    << to_print(type) << "'";
                return mlir::failure();
            }
        }

        // ...and only its own values are values of it: a literal, a tuple, a @value interface value or
        // an object of the same fields is not one (its constructor never ran). With null or undefined
        // it is `V | null` (the cases below).
        if (auto destClassInfo = getValueClassInfo(type);
            destClassInfo && !isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::OptionalType, mlir_ts::UnionType>(valueType))
        {
            // Discovery sees results not resolved yet - a method calling one declared after it gives
            // `void` - and keeps going, as it does for any other cast it cannot make yet. Its IR is
            // thrown away; the final pass checks the real conversion.
            if (genContext.dummyRun || genContext.allowPartialResolve)
            {
                return V(builder.create<mlir_ts::CastOp>(location, type, value));
            }

            emitError(location) << TSLANG_CODE(20347) << "type '" << to_print(valueType) << "' cannot be converted to the @" VALUE_DECORATOR " class '"
                                << destClassInfo->name << "'";
            return mlir::failure();
        }

        // A @value type is laid out as its storage tuple. Converting to one is converting to that
        // tuple - a field copy in the target's order - and taking the tuple as the value; converting
        // from one is converting its tuple, which boxes a copy for `any`, `Object` or an ordinary
        // interface. So a @value value never reaches the tuple paths below as itself. With null,
        // undefined, an optional or a union on either side it is the cases below (`T | null`).
        if (auto destValueType = dyn_cast<mlir_ts::ValueType>(type))
        {
            // ...and it has no null pointer: a missing value is written `T | null` (an optional
            // value), even where null checks are not strict
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(valueType))
            {
                emitError(location) << TSLANG_CODE(20348) << "a @" VALUE_DECORATOR " type has no null; write '" << to_print(type) << " | null'";
                return mlir::failure();
            }

            // one that may be missing is read as the value it holds, and throws when it holds none
            // (under `@strict-null false`, where TypeScript would throw only at a later read)
            if (MLIRTypeHelper::getMissingValueElement(valueType))
            {
                auto present = mlirGenPresentValue(location, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(present)
                return cast(location, type, V(present), genContext, disableStrictNullCheck);
            }

            if (!isa<mlir_ts::OptionalType, mlir_ts::UnionType>(valueType))
            {
                CAST_A(storage, location, destValueType.getStorageType(), valueStorage(location, value), genContext);
                // -mm=own: an object's fields read into a @value (`const back: Ray = tl` of an object type) are made into
                // the value as a literal's are, so the value is an unboxed record that borrows them (spec 36); a tuple
                // made of the fields read was a second reference of each
                mlir::Value storageValue = V(storage);
                auto createTupleOp = storageValue.getDefiningOp<mlir_ts::CreateTupleOp>();
                auto storageTuple = dyn_cast<mlir_ts::TupleType>(destValueType.getStorageType());
                if (compileOptions.memoryModel == MemoryModelOwn && !ownGlobalBoxTakesFields() && createTupleOp &&
                    storageTuple && isa<mlir_ts::ObjectType>(valueType) && storageValue.use_empty())
                {
                    SmallVector<mlir::Value> fields(createTupleOp.getOperands().begin(), createTupleOp.getOperands().end());
                    storageValue = ownTupleOfFields(location, storageTuple, fields);
                    createTupleOp->erase();
                }

                return V(builder.create<mlir_ts::CastOp>(location, destValueType, storageValue));
            }
        }
        else if (isa<mlir_ts::ValueType>(valueType) && !isa<mlir_ts::OptionalType, mlir_ts::UnionType>(type))
        {
            // its own `[Symbol.toPrimitive]`, as an ordinary class's (below, it is the tuple of its fields, with no methods)
            if (auto className = classNameOfObject(valueType))
            {
                auto classInfo = getClassInfoByFullName(className.getValue());
                if (classInfo && classInfo->findMethod(SYMBOL_TO_PRIMITIVE))
                {
                    if (auto result = castViaToPrimitive(location, type, value, valueType, genContext))
                    {
                        return *result;
                    }
                }
            }

            // (said here, of the class, for the same reason)
            if (areHeldUnalike(type, mlir::cast<mlir_ts::ValueType>(valueType).getStorageType()))
            {
                if (!genContext.typeParamsWithArgs.empty())
                {
                    return mlirGenThrowTypeError(location, type, "Can't cast a value to a type it is not of", genContext);
                }

                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }

            return cast(location, type, valueStorage(location, value), genContext, disableStrictNullCheck);
        }
        // one that may be missing is true when it holds a value, as an object is
        else if (isa<mlir_ts::BooleanType>(type) && MLIRTypeHelper::getMissingValueElement(valueType))
        {
            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            return mlirGenBinaryValues(location, SyntaxKind::ExclamationEqualsToken, value, nullValue, genContext);
        }

        // `unknown` holds what `any` does, the same box: a value is boxed into it as into `any`, and
        // read out of it as out of `any`. A value put into `unknown` was the address of a copy of it,
        // which the way back read as the value itself (`(<C>u).n` read the stack slot holding the
        // object pointer as the object).
        if (isa<mlir_ts::UnknownType>(type) && !isa<mlir_ts::AnyType>(valueType))
        {
            CAST_A(boxed, location, getAnyType(), value, genContext);
            auto unknownValue = builder.create<mlir_ts::CastOp>(location, type, boxed);
            // a box made here is fresh: the `unknown` is that box, and carries its reference to whoever takes it,
            // as the box would (`u = "a" + i` stores it as `a = ...` of an `any` does; TSLANG 168)
            if (auto *boxOp = boxed.getDefiningOp(); boxOp && boxOp->hasAttr(OWNED_RESULT_ATTR_NAME)
                && !boxOp->hasAttr(OWNED_RESULT_CONSUMED_ATTR_NAME))
            {
                boxOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                unknownValue->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            return V(unknownValue);
        }

        if (isa<mlir_ts::UnknownType>(valueType) && !isa<mlir_ts::AnyType>(type))
        {
            // `x as unknown as T` under -mm=own: the box itself is cast back, as `x as any as T` casts it, and only
            // borrows what it holds (classifyBorrowingBoxes, #2793)
            if (auto viewOp = value.getDefiningOp<mlir_ts::CastOp>();
                viewOp && compileOptions.memoryModel == MemoryModelOwn && viewOp->use_empty()
                && isa<mlir_ts::AnyType>(viewOp.getIn().getType()) && viewOp->hasAttr(OWNED_RESULT_ATTR_NAME))
            {
                auto box = viewOp.getIn();
                box.getDefiningOp()->removeAttr(OWNED_RESULT_CONSUMED_ATTR_NAME);
                viewOp->erase();
                return cast(location, type, box, genContext, disableStrictNullCheck);
            }

            auto boxed = builder.create<mlir_ts::CastOp>(location, getAnyType(), value);
            return cast(location, type, boxed, genContext, disableStrictNullCheck);
        }

        // see isCppVTableClass: `any` is unboxed and an interface made by asking the object
        if ((isa<mlir_ts::AnyType>(valueType) && isCppVTableClass(type))
            || ((isa<mlir_ts::AnyType>(type) || isa<mlir_ts::InterfaceType>(type)) && isCppVTableClass(valueType)))
        {
            emitError(location) << TSLANG_CODE(20349) << "can't cast '" << to_print(valueType) << "' to '" << to_print(type)
                                << "': a @" CPP_VTABLE " class's objects are C++ objects, with no type information";
            return mlir::failure();
        }

        // a function given to `{ (x: number): string; desc?: string }`: the object it is the `.call` of, whose other fields are
        // absent until the program sets them, as one given to such an interface has (castToInterfaceSpecialCases, #2295)
        if (auto callType = mth.isAnyFunctionType(valueType) ? callableObjectCallType(type) : mlir::Type())
        {
            SmallVector<mlir::Value> fieldValues;
            for (auto [index, field] : llvm::enumerate(callableObjectFields(type).getFields()))
            {
                if (index == 0)
                {
                    CAST_A(callValue, location, callType, value, genContext);
                    fieldValues.push_back(callValue);
                    continue;
                }

                auto fieldValue = absentFieldValue(location, field.type, genContext);
                fieldValues.push_back(fieldValue ? fieldValue : builder.create<mlir_ts::DefaultOp>(location, field.type).getResult());
            }

            auto callObject = builder.create<mlir_ts::CreateTupleOp>(location, callableObjectFields(type), fieldValues);
            return cast(location, type, callObject, genContext);
        }

        // ...and such an object given as a function is its `.call` (#2441)
        if (mth.isAnyFunctionType(type) && !isa<mlir_ts::OptionalType>(type) && callableObjectCallType(valueType))
        {
            auto callValue = mlirGenPropertyAccessExpression(location, value, CALL_FIELD_NAME, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(callValue)
            return cast(location, type, V(callValue), genContext);
        }

        if (mlir::failed(verifyCastPreconditions(location, type, valueType, disableStrictNullCheck)))
        {
            return mlir::failure();
        }

        // Without strict null checks `A | B | null` is stored with no null member where each member holds null in its
        // own pointer (needsNullMember): null is given to it as one of them - "'ts.Cast' op type ['!ts.null'] can't
        // be stored in [...]" (#1501)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && isa<mlir_ts::NullType>(valueType)
            && !compileOptions.strictNullChecks && mth.isNullAbsorbingUnion(unionType)
            && llvm::none_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); }))
        {
            CAST_A(nullMember, location, unionType.getTypes().front(), value, genContext);
            return V(builder.create<mlir_ts::CastOp>(location, type, nullMember));
        }

        if (auto enumType = dyn_cast<mlir_ts::EnumType>(valueType))
        {
            value = builder.create<mlir_ts::CastOp>(location, enumType.getElementType(), value);
            valueType = value.getType();
        }        

        if (auto result = castViaToPrimitive(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castToStringSpecialCases(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castToInterfaceSpecialCases(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castTupleLikeVariants(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castConstArrayToArray(location, type, value, valueType, genContext))
        {
            return *result;
        }

        // ...of values (`e("a", [n, s])` of an `e<K extends keyof M>(name: K, v: M[K])`, #2673): made before K was known, an
        // array of `number | string`. Nothing has it yet: the tuple is made of what it was made of, and it is not made
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type); tupleType && isa<mlir_ts::ArrayType>(valueType))
        {
            auto arrayOp = value.getDefiningOp<mlir_ts::CreateArrayOp>();
            auto isPosition = [](const mlir_ts::FieldInfo &field) { return !field.id && !field.isRest; };
            if (arrayOp && value.use_empty() && arrayOp->getNumOperands() == tupleType.size()
                && llvm::all_of(tupleType.getFields(), isPosition))
            {
                SmallVector<mlir::Value> elements(arrayOp->getOperands());
                while (auto retainOp = dyn_cast_or_null<mlir_ts::RetainOp>(arrayOp->getPrevNode()))
                {
                    if (!llvm::is_contained(elements, retainOp->getOperand(0)))
                    {
                        break;
                    }

                    retainOp->erase();
                }

                arrayOp->erase();
                SmallVector<mlir::Value> values;
                for (auto [element, field] : llvm::zip(elements, tupleType.getFields()))
                {
                    auto castOp = element.getDefiningOp<mlir_ts::CastOp>();
                    auto isMember = castOp && isa<mlir_ts::UnionType>(element.getType());
                    CAST_A(castedElement, location, field.type, isMember ? castOp.getIn() : element, genContext);
                    values.push_back(castedElement);
                    if (isMember && castOp->use_empty())
                    {
                        castOp->erase();
                    }
                }

                return V(builder.create<mlir_ts::CreateTupleOp>(location, tupleType, values));
            }
        }

        // an array literal given as a tuple of positions (`swap([1, 2])` of a `swap<T>([a, b]: [T, T])`, #1826): the tuple
        // of its elements, each cast to its position's type. The literal's data was read as the tuple's layout
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type); tupleType && isa<mlir_ts::ConstArrayType>(valueType))
        {
            // ...to one ending in a rest element (`first([1, 2, 3])` of `first<T>(t: [T, ...T[]])`, #2018): the tuple of
            // its elements, then that one (castTupleToTuple)
            auto arraySize = mlir::cast<mlir_ts::ConstArrayType>(valueType).getSize();
            if (tupleType.size() > 0 && tupleType.getFields().back().isRest && arraySize >= (int64_t)tupleType.size() - 1)
            {
                auto restElementType = mlir::cast<mlir_ts::ArrayType>(tupleType.getFields().back().type).getElementType();
                SmallVector<mlir_ts::FieldInfo> elementFields;
                for (auto index = 0; index < arraySize; index++)
                {
                    elementFields.push_back({mlir::Attribute(),
                                             index < (int64_t)tupleType.size() - 1 ? tupleType.getFieldInfo(index).type : restElementType,
                                             false, mlir_ts::AccessLevel::Public});
                }

                CAST_A(elements, location, getTupleType(elementFields), value, genContext);
                return cast(location, tupleType, elements, genContext);
            }

            auto constOp = value.getDefiningOp<mlir_ts::ConstantOp>();
            auto elementAttrs = constOp ? dyn_cast<mlir::ArrayAttr>(constOp.getValue()) : mlir::ArrayAttr();
            // (a nested pattern's place, `[[x, y] = [4, 5]]`, is named `.be...` and is a position too, #1920)
            auto positional = llvm::all_of(tupleType.getFields(), [](const mlir_ts::FieldInfo &field) {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                return !name || name.getValue().starts_with(".be");
            });
            auto elementType = mlir::cast<mlir_ts::ConstArrayType>(valueType).getElementType();
            // (an element that is an array, `[[], []]` given as `[number[], number[]]` (#1832): a constant array of its own,
            // cast to its position as it is)
            mlir::Type nestedElementType;
            if (auto nestedArrayType = dyn_cast<mlir_ts::ArrayType>(elementType))
            {
                nestedElementType = nestedArrayType.getElementType();
            }
            else if (auto nestedConstArrayType = dyn_cast<mlir_ts::ConstArrayType>(elementType))
            {
                nestedElementType = nestedConstArrayType.getElementType();
            }

            auto elementsMade = elementAttrs && llvm::all_of(elementAttrs, [&](mlir::Attribute attr) {
                auto nestedAttrs = dyn_cast<mlir::ArrayAttr>(attr);
                return !nestedAttrs || (nestedElementType && llvm::none_of(nestedAttrs, [](mlir::Attribute inner) { return isa<mlir::ArrayAttr>(inner); }));
            });
            // (a position past the literal's end is undefined, where its type takes it: `function g([x] = []) {}` reads x as
            // undefined. It was read past the literal's data, and the program crashed, #1920)
            // (an optional element of a tuple type, `[string?, number?]`, is not there: `[]` given as one has length 0,
            // which the tuple of optionals made otherwise keeps - a pattern's place, `.be...`, is one that is there)
            auto takesUndefined = [&](const mlir_ts::FieldInfo &field) {
                auto fieldType = field.type;
                if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::UndefinedType>(fieldType))
                {
                    return true;
                }

                if (isa<mlir_ts::OptionalType>(fieldType))
                {
                    auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    return name && name.getValue().starts_with(".be");
                }

                auto unionType = dyn_cast<mlir_ts::UnionType>(fieldType);
                return unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::UndefinedType>(member); });
            };
            auto shortOnlyOfUndefined = elementAttrs && elementAttrs.size() < tupleType.getFields().size()
                && llvm::all_of(tupleType.getFields().drop_front(elementAttrs.size()),
                                [&](const mlir_ts::FieldInfo &field) { return takesUndefined(field); });
            if (positional && elementsMade && (elementAttrs.size() >= tupleType.getFields().size() || shortOnlyOfUndefined))
            {
                SmallVector<mlir::Value> values;
                for (auto [index, field] : llvm::enumerate(tupleType.getFields()))
                {
                    if (index >= elementAttrs.size())
                    {
                        mlir::Value undefinedValue = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
                        CAST_A(castedUndefined, location, field.type, undefinedValue, genContext);
                        values.push_back(castedUndefined);
                        continue;
                    }

                    auto nestedAttrs = dyn_cast<mlir::ArrayAttr>(elementAttrs[index]);
                    mlir::Value element = nestedAttrs
                        ? builder.create<mlir_ts::ConstantOp>(location, getConstArrayType(nestedElementType, nestedAttrs.size()), nestedAttrs)
                        : builder.create<mlir_ts::ConstantOp>(location, elementType, elementAttrs[index]);
                    CAST_A(castedElement, location, field.type, element, genContext);
                    values.push_back(castedElement);
                }

                return V(builder.create<mlir_ts::CreateTupleOp>(location, tupleType, values));
            }
        }

        if (auto result = castToOptionalType(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castToTaggedUnionType(location, type, value, valueType, genContext))
        {
            return *result;
        }

        if (auto result = castToNullableUnionType(location, type, value, valueType, genContext))
        {
            return *result;
        }

        // const dest: cast via the unwrapped source type instead
        if (auto constType = dyn_cast<mlir_ts::ConstType>(type))
        {
            // TODO: we can't convert array to const array

            auto currType = valueType;
            if (auto refType = dyn_cast<mlir_ts::RefType>(currType))
            {
                type = refType.getElementType();
            }
            else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(currType))
            {
                type = mth.convertTupleTypeToConstTupleType(tupleType);
            }
            else
            {
                return value;
            }
        }

        // a reference is the address of what it refers to: one to a number (a double) handed on as a
        // `Ref<f32>` is a `double*` read as a `float*`. Numbers referred to must be laid out alike
        if (auto destRefType = dyn_cast<mlir_ts::RefType>(type))
        {
            if (auto srcRefType = dyn_cast<mlir_ts::RefType>(valueType))
            {
                // {is float, width} of a scalar number, or none
                auto layoutOf = [](mlir::Type elementType) -> std::optional<std::pair<bool, unsigned>> {
                    if (isa<mlir_ts::NumberType>(elementType))
                    {
                        return std::make_pair(true, 64u);
                    }

                    if (auto floatType = dyn_cast<mlir::FloatType>(elementType))
                    {
                        return std::make_pair(true, floatType.getWidth());
                    }

                    if (auto intType = dyn_cast<mlir::IntegerType>(elementType); intType && intType.getWidth() > 1)
                    {
                        return std::make_pair(false, intType.getWidth());
                    }

                    return std::nullopt;
                };

                auto srcLayout = layoutOf(srcRefType.getElementType());
                auto destLayout = layoutOf(destRefType.getElementType());
                if (srcLayout && destLayout && *srcLayout != *destLayout)
                {
                    emitError(location) << TSLANG_CODE(20350) << "a reference to " << to_print(srcRefType.getElementType())
                                        << " can't be used as a reference to " << to_print(destRefType.getElementType())
                                        << ": what it refers to is laid out otherwise";
                    return mlir::failure();
                }
            }
        }

        if (auto result = castFromSourceSpecialCases(location, type, value, valueType, genContext))
        {
            return *result;
        }

        // `key: (x: T) => number = Number`, `const o: { f: (x: number) => string } = { f: String }`: what the library's class
        // converts to, wherever a function is wanted of it (#3010; an argument is, in convertersAsCallbacks)
        if (auto converterType = dyn_cast<mlir_ts::ClassType>(valueType); converterType && value.getDefiningOp<mlir_ts::ClassRefOp>()
            && mth.isAnyFunctionType(mth.stripOptionalType(type))
            && llvm::is_contained({"String", "Number", "Boolean", "BigInt"}, converterType.getName().getValue())
            && defaultLibClassNames.contains(converterType.getName().getValue()))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto converter = nf.createIdentifier(stows(converterType.getName().getValue().str()));
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            GenContext converterGenContext(genContext);
            converterGenContext.clearReceiverTypes();
            converterGenContext.receiverFuncType = mth.stripOptionalType(type);
            auto function = mlirGen(converterAsArrow(converter, undefined), converterGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(function)
            return cast(location, type, V(function), genContext);
        }

        if (mlir::failed(verifyFunctionCastRules(location, type, value, valueType, genContext)))
        {
            return mlir::failure();
        }

        if (auto result = castExtensionFunctionType(location, type, value, valueType))
        {
            return *result;
        }

        // (in a function made for given types it may be code they never reach - `typeof value == "number"` of a T that is an
        // object, the other members of a union the cast made for it asks for -: it throws where it is reached)
        if (!genContext.typeParamsWithArgs.empty() && areHeldUnalike(type, valueType))
        {
            return mlirGenThrowTypeError(location, type, "Can't cast a value to a type it is not of", genContext);
        }

        if (mlir::failed(verifyCastCompatibility(location, type, valueType)))
        {
            return mlir::failure();
        }

        // a constant array (`const a: any = [1, 2]`) is boxed as the array it makes: `<number[]>a`, and its keys read
        // through `any`, read the box as an array, and a constant array's is not one (a crash)
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(valueType); constArrayType && isa<mlir_ts::AnyType>(type))
        {
            auto arrayType = mlir_ts::ArrayType::get(mth.wideStorageType(constArrayType.getElementType()));
            CAST_A(arrayValue, location, arrayType, value, genContext);
            return cast(location, type, arrayValue, genContext, disableStrictNullCheck);
        }

        // Boxing into `any` makes the box an owner of what it now holds, and it has to take a
        // reference to say so: an `any` releases its payload through the type tag beside it when
        // the box dies (`buildBody`, AnyType). Nothing took one. The payload was copied in, and
        // where it arrived carrying a reference of its own - a closure, whose `__owned_result`
        // is the box of captured variables it was built over - §9.30 gave that reference back at
        // the end of the block and left the `any` pointing at freed memory. Reachable wherever
        // the boxed value outlives the block that boxed it, `fns.push(qux2)` into an `any[]`
        // being the shape that found it (§9.36).
        if (isa<mlir_ts::AnyType>(type))
        {
            mlirGenRetainCaptured(location, mlir::ValueRange{value});

            // a function boxed in an `any` can be called through it (user ruling 11-18): its adapter
            if (isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(valueType))
            {
                ensureAnyCallAdapter(location, valueType, genContext);
            }

            // ...and a key of a tuple, class, interface or array boxed in one read through it (user ruling 11-19):
            // its keys adapter, for each of a union's members it may hold
            auto ensureKeys = [&](mlir::Type boxedType) {
                boxedType = TypeOfOpHelper::typeOfBaseType(boxedType);
                // (an object literal with a function written in it, `{ n: 1, f: () => 0 }`, is an object: the
                // function takes it as `this`)
                if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::ClassType,
                        mlir_ts::InterfaceType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(boxedType))
                {
                    ensureAnyKeysAdapter(location, boxedType, genContext);
                }
            };

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(valueType))
            {
                for (auto member : unionType.getTypes())
                {
                    ensureKeys(member);
                }
            }
            else
            {
                ensureKeys(valueType);
            }
        }

        auto castResult = builder.create<mlir_ts::CastOp>(location, type, value);

        // a pointer read as a string: a string of the program's own, made of the text there now (null stays null)
        // (`p: Ref<char> | null` too, which is held as the pointer)
        auto isPointer = [](mlir::Type member) { return isa<mlir_ts::OpaqueType, mlir_ts::RefType>(member); };
        auto pointerOrNull = dyn_cast<mlir_ts::UnionType>(valueType);
        if (isa<mlir_ts::StringType>(type) &&
            (isPointer(valueType) || (pointerOrNull && llvm::any_of(pointerOrNull.getTypes(), isPointer) &&
                                      llvm::all_of(pointerOrNull.getTypes(), [&](mlir::Type member) {
                                          return isPointer(member) || isa<mlir_ts::NullType>(member);
                                      }))))
        {
            return V(copyOfCText(location, castResult));
        }

        // Printing a number into a string allocates one, and nothing was giving it back: in
        // `"s" + k` the conversion's result is read by the concatenation and then forgotten -
        // not received by anything, so not a receiver's to release, and not marked, so not
        // §9.30's either. It is the plainest allocation in the language and it leaked every
        // time (§9.37).
        if (isa<mlir_ts::StringType>(type) && mlir_ts::castToStringAllocates(valueType))
        {
            markFreshBlockOwned(location, castResult);
        }

        // Boxing into `any` allocates the box, and the cast handed it back with no reference at
        // all: a box a `let` holds was retained by the `let` and freed, but one held by a folded
        // `const`, or passed straight to a call, was never released (1M `const a: any = new C()`:
        // rc 66 MB, gc 6 MB). The box takes the payload's reference above; this is the box's own.
        // An `any` cast to `any` is the same box, and allocates nothing.
        if (isa<mlir_ts::AnyType>(type) && !isa<mlir_ts::AnyType>(valueType))
        {
            markFreshBlockOwned(location, castResult);
        }

        return V(castResult);
    }

    mlir::LogicalResult MLIRGenImpl::verifyCastPreconditions(mlir::Location location, mlir::Type type, mlir::Type valueType, bool disableStrictNullCheck)
    {
        if (auto litType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            if (auto valLitType = dyn_cast<mlir_ts::LiteralType>(valueType))
            {
                if (litType.getValue() != valLitType.getValue())
                {
                    emitError(location) << TSLANG_CODE(20351) << "can't cast from literal type: '" << valLitType.getValue() << "' to '" << litType.getValue() << "'";
                    return mlir::failure();
                }
            }
        }

        // strict null
        if (compileOptions.strictNullChecks && !disableStrictNullCheck)
        {
            auto effectiveType = type;
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(effectiveType)) {
                effectiveType = optType.getElementType();
            }

            if (isa<mlir_ts::NullType>(valueType))
            {
                if (!isa<mlir_ts::NullType, mlir_ts::AnyType, mlir_ts::UnknownType>(effectiveType))
                {
                    // (a member may be a union or an optional of its own: `[null, undefined, "abc", 1.5]`'s element type,
                    // `number | null | string | undefined`, holds null inside, #1809)
                    std::function<bool(mlir::Type)> hasNullOrAnyIn = [&](mlir::Type member) -> bool {
                        if (member == valueType || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(member))
                        {
                            return true;
                        }

                        if (auto optType = dyn_cast<mlir_ts::OptionalType>(member))
                        {
                            return hasNullOrAnyIn(optType.getElementType());
                        }

                        if (auto unionType = dyn_cast<mlir_ts::UnionType>(member))
                        {
                            return llvm::any_of(unionType.getTypes(), hasNullOrAnyIn);
                        }

                        return false;
                    };
                    auto hasNullOrAny = isa<mlir_ts::UnionType>(effectiveType) && hasNullOrAnyIn(effectiveType);

                    if (!hasNullOrAny)
                    {
                        emitError(location) << TSLANG_CODE(20352) << "can't cast from 'null' to '" << to_print(type) << "' in 'strict null mode'";
                        return mlir::failure();
                    }
                }
            }
        }

        return mlir::success();
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castViaToPrimitive(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        if ((isa<mlir_ts::StringType>(type)
            || isa<mlir_ts::NumberType>(type)
            || isa<mlir_ts::BigIntType>(type)
            || isa<mlir_ts::BooleanType>(type)
            || isa<mlir_ts::UndefinedType>(type)
            || isa<mlir_ts::SymbolType>(type)
            || isa<mlir_ts::NullType>(type))
            && (isa<mlir_ts::ClassType>(valueType)
                || isa<mlir_ts::ValueType>(valueType)
                || isa<mlir_ts::ClassStorageType>(valueType)
                || isa<mlir_ts::ObjectType>(valueType)
                || isa<mlir_ts::InterfaceType>(valueType)
                || isa<mlir_ts::TupleType>(valueType)
                || isa<mlir_ts::ConstTupleType>(valueType)))
        {
            // check if we need to call toPrimitive
            if (auto toPrimitiveType = evaluateProperty(location, value, SYMBOL_TO_PRIMITIVE, genContext))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                Expression hint;

                mlir::TypeSwitch<mlir::Type>(type)
                    .template Case<mlir_ts::StringType>([&](auto) {
                        hint = nf.createStringLiteral(S("string"));
                    })
                    .template Case<mlir_ts::NumberType>([&](auto) {
                        hint = nf.createStringLiteral(S("number"));
                    })
                    .template Case<mlir_ts::BigIntType>([&](auto) {
                        hint = nf.createStringLiteral(S("bigint"));
                    })
                    .template Case<mlir_ts::BooleanType>([&](auto) {
                        hint = nf.createStringLiteral(S("boolean"));
                    })
                    .template Case<mlir_ts::UndefinedType>([&](auto) {
                        hint = nf.createStringLiteral(S(UNDEFINED_NAME));
                    })
                    .template Case<mlir_ts::SymbolType>([&](auto) {
                        hint = nf.createStringLiteral(S("symbol"));
                    })
                    .template Case<mlir_ts::NullType>([&](auto) {
                        hint = nf.createStringLiteral(S("null"));
                    })
                    .Default([&](auto type) {});

                auto callResult = mlirGenCallThisMethod(location, value, SYMBOL_TO_PRIMITIVE, undefined, {hint}, genContext);
                EXIT_IF_FAILED(callResult);
                auto callResultValue = V(callResult);
                // a union it gives (`string | number`) is cast by the member it holds: read as the hint's type it was
                // a string's pointer read as a number (`+o` of a toPrimitive giving "5" was 1.09e-311, #2004)
                auto castValue = cast(location, type, callResultValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(castValue);
                return castValue;
            }
        }

        return std::nullopt;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToStringSpecialCases(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        if (auto stringType = dyn_cast<mlir_ts::StringType>(type))
        {
            // what an `any` holds, by its `typeof` (ANY_STRING_HELPER_SOURCE; under -mm=own, which reads no `any` by
            // key, ANY_STRING_OWN_HELPER_SOURCE, #2039)
            if (isa<mlir_ts::AnyType>(valueType))
            {
                return callAnyStringHelper(location, value, false, false, genContext);
            }

            // an `object` is that box too: its bytes were taken for a text's (#2641)...
            if (isBoxedObject(valueType))
            {
                CAST_A(anyValue, location, getAnyType(), value, genContext);
                return callAnyStringHelper(location, anyValue, false, false, genContext);
            }

            // ...and under -mm=own the object's address, which says nothing of what is there
            if (isUntypedObject(valueType))
            {
                return callInspectHelper(location, "object_string",
                    "function __object_string<TObjectString>(__v: TObjectString): string {\n"
                    "    return __v === null ? \"null\" : \"[object Object]\";\n"
                    "}\n",
                    value, genContext);
            }

            // a dictionary: its `toString` is an entry of it, which it may not have and which is no function
            if (dictionaryClassInfoOf(valueType, genContext) && !value.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("[object Object]")));
            }

            if (auto classType = dyn_cast<mlir_ts::ClassType>(valueType))
            {
                // the class itself (`f += ""` of a `class f {}`): it has no instance to call a method of (the error
                // named the hidden accessor, "Class member 'get_toStringTag' can't be found")
                if (value.getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    emitError(location) << TSLANG_CODE(20353) << "the class '" << to_print(valueType)
                                        << "' itself can't be converted to a string";
                    return mlir::failure();
                }

                // (asked of the class first: a call that fails to be made is an error kept, which failed the run that finds
                // the result of `(a: A) => String(a)`, #1704)
                // (its own `toString` comes first, #2233)
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (!classInfo || (classInfo->findMethod("get_" SYMBOL_TO_STRING_TAG) && !classInfo->findMethod(TO_STRING)))
                {
                    auto res = mlirGenCallThisMethod(location, value, "get_" SYMBOL_TO_STRING_TAG, undefined, undefined, genContext);
                    if (!res.failed_or_no_value())
                    {
                        // (it was the tag alone, #2294)
                        CAST_A(tag, location, stringType, V(res), genContext);
                        auto before = V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("[object ")));
                        auto after = V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("]")));
                        return concatStrings(location, {before, tag, after});
                    }
                }

                // a class with no `toString` of its own nor of a base (`abstract class A`): a subclass's, found at run time
                // as an `any`'s is, else "[object Object]" (#1775); it was "can't resolve property 'toString'". Not under -mm=own, which reads no `any` by key
                if (compileOptions.memoryModel != MemoryModelOwn && !evaluateProperty(location, value, TO_STRING, genContext))
                {
                    CAST_A(anyValue, location, getAnyType(), value, genContext);
                    return callAnyStringHelper(location, anyValue, false, false, genContext);
                }

                // ...under -mm=own "[object Object]", as gc and rc give a class with none (`print(v)`, a sort's default
                // comparison of class instances made though a comparison is given): it was "Class member 'toString'
                // can't be found" (#2036, #2056). Not where a subclass of the module has one (`const a: A = new B()`):
                // that one, found at run time under gc and rc, would be missed - an error, as before
                auto subclassHasToString = [&]() {
                    for (auto &other : moduleClasses)
                    {
                        if (!other->findMethod(TO_STRING))
                        {
                            continue;
                        }

                        for (auto *base = other->baseClasses.empty() ? nullptr : other->baseClasses.front().get(); base;
                             base = base->baseClasses.empty() ? nullptr : base->baseClasses.front().get())
                        {
                            if (base->classType == classType)
                            {
                                return true;
                            }
                        }
                    }

                    return false;
                };
                if (compileOptions.memoryModel == MemoryModelOwn && !evaluateProperty(location, value, TO_STRING, genContext) &&
                    !subclassHasToString())
                {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr("[object Object]")));
                }

                return mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
            }

            if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(valueType))
            {
                return castInterfaceToString(location, value, interfaceType, false, genContext);
            }

            // `String([1, 2])` is "1,2": the array's toString, as a run-time array's
            if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(valueType))
            {
                CAST_A(arrayValue, location, getArrayType(constArrayType.getElementType()), value, genContext);
                return cast(location, stringType, arrayValue, genContext);
            }
            // the J[] of a type alias that holds itself: its text has the text of a J in it, which is that of a J[] again.
            // The library's `join` was made while it was being made
            else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(valueType);
                     arrayType && isa<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement()))
            {
                auto elementUnion = dyn_cast<mlir_ts::UnionType>(arrayType.getElementType());
                auto hasNull = elementUnion && llvm::any_of(elementUnion.getTypes(), [](mlir::Type member) {
                    return isa<mlir_ts::NullType>(member); });
                auto name = hasNull ? "recursive_join_null" : "recursive_join";
                return callInspectHelper(location, name,
                    "function __" + std::string(name) + "<TRecursiveJoin>(__a: TRecursiveJoin[]): string {\n"
                    "    let __s = \"\";\n"
                    "    for (let __i = 0; __i < __a.length; __i++) {\n"
                    "        if (__i > 0) __s += \",\";\n" +
                    std::string(hasNull ? "        if (__a[__i] !== null) __s += __a[__i];\n" : "        __s += __a[__i];\n") +
                    "    }\n"
                    "    return __s;\n"
                    "}\n",
                    value, genContext);
            }
            else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(valueType))
            {
                // we evaluate property to allow to compile code in "generic methods" with "typeof" conditions
                // if we throw error here generic method with "if (false)" condition will generate code which
                // will be removed but because of error, the compilation process will be stopped
                if (auto toStringMethod = evaluateProperty(location, value, TO_STRING, genContext))
                {
                    return mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
                }

                // no default library: the elements joined by ",", as Array.prototype.toString does
                // (one that is null or undefined is "", #1674)
                auto elementType = arrayType.getElementType();
                auto elementUnion = dyn_cast<mlir_ts::UnionType>(elementType);
                auto isMissing = [](mlir::Type member) { return isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member); };
                auto mayBeMissing = isa<mlir_ts::OptionalType, mlir_ts::AnyType, mlir_ts::UnknownType>(elementType)
                    || isMissing(elementType) || (elementUnion && llvm::any_of(elementUnion.getTypes(), isMissing));
                auto name = std::string(mayBeMissing ? "array_join_missing" : "array_join");
                return callInspectHelper(location, name,
                    "function __" + name + "<TArrayJoin>(__a: TArrayJoin[]): string {\n"
                    "    let __s = \"\";\n"
                    "    for (let __i = 0; __i < __a.length; __i++) {\n"
                    "        if (__i > 0) __s += \",\";\n" +
                    std::string(mayBeMissing ? "        if (__a[__i] != null) __s += __a[__i];\n" : "        __s += __a[__i];\n") +
                    ""
                    "    }\n"
                    "    return __s;\n"
                    "}\n",
                    value, genContext);
            }

            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(valueType);
                objectType && isa<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                if (evaluateProperty(location, value, TO_STRING, genContext))
                {
                    return mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
                }

                return V(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr("[object Object]")));
            }

            if (auto srcConstTupleType = dyn_cast<mlir_ts::ConstTupleType>(valueType))
            {
                if (auto toStringMethod = evaluateProperty(location, value, TO_STRING, genContext))
                {
                    return mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
                }

                return castTupleToString(location, value, mth.convertConstTupleTypeToTupleType(srcConstTupleType),
                    srcConstTupleType.getFields(), false, genContext);
            }
            else if (auto srcTupleType = dyn_cast<mlir_ts::TupleType>(valueType))
            {
                if (auto toStringMethod = evaluateProperty(location, value, TO_STRING, genContext))
                {
                    return mlirGenCallThisMethod(location, value, TO_STRING, undefined, undefined, genContext);
                }

                // `type Ast = number | [string, Ast, Ast]`: a function of the type, whose text of an element calls it again
                // (made inline it has no end, #2223)
                if (llvm::any_of(srcTupleType.getFields(), [](auto &field) { return !!MLIRTypeHelper::boxedAliasBody(field.type); }))
                {
                    std::string source;
                    for (auto [index, field] : enumerate(srcTupleType.getFields()))
                    {
                        auto elementType = MLIRTypeHelper::boxedAliasBody(field.type);
                        auto elementUnion = dyn_cast<mlir_ts::UnionType>(elementType ? elementType : field.type);
                        auto hasNull = elementUnion && llvm::any_of(elementUnion.getTypes(), [](mlir::Type member) {
                            return isa<mlir_ts::NullType>(member); });
                        auto element = "__t[" + std::to_string(index) + "]";
                        source += index > 0 ? "    __s += \",\";\n" : "";
                        source += (hasNull ? "    if (" + element + " !== null) __s += " : "    __s += ") + element + ";\n";
                    }

                    auto helperName = "recursive_tuple_text_" + std::to_string(MLIRHelper::hashOfType(srcTupleType));
                    return callInspectHelper(location, helperName,
                        "function __" + helperName + "<TRecursiveTuple>(__t: TRecursiveTuple): string {\n"
                        "    let __s = \"\";\n" + source +
                        "    return __s;\n"
                        "}\n",
                        value, genContext);
                }

                return castTupleToString(location, value, srcTupleType, srcTupleType.getFields(), false, genContext);
            }
        }

        return std::nullopt;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToInterfaceSpecialCases(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            // null (or undefined) is an interface over a null `this`, seen through the interface's null
            // vtable, whose methods throw (mlirGenNullInterfaceVTable). It stays the cast the ownership
            // passes know holds nothing; the cast names the vtable, and the lowering puts it in.
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(valueType))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                if (!interfaceInfo)
                {
                    return std::nullopt;
                }

                return mlirGenNullInterfaceVTableCast(location, interfaceType, interfaceInfo, genContext, value);
            }

            // a function given to an interface of one call signature that stays an interface (it names another such
            // interface, `interface A { (x: number): B }`, `interface B { (s: string): A }`: callSignatureOnlyType) is
            // an object of one field, `.call`, which a call of the interface calls. It was "invalid cast".
            if (mth.isAnyFunctionType(valueType))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                // ...and with fields too (`interface Formatter { (v: number): string; prefix: string }`, a function that carries
                // a field, #1885): the object has them after `.call`, each as it is when absent until the program sets it
                auto onlyCallSignature = interfaceInfo && interfaceInfo->accessors.empty()
                    && interfaceInfo->indexes.empty() && !interfaceInfo->hasNew && interfaceInfo->extends.empty()
                    && interfaceInfo->methods.size() == 1 && interfaceInfo->methods.front().name == CALL_FIELD_NAME
                    && interfaceInfo->methods.front().funcType && !interfaceInfo->methods.front().genericSignature;
                // ...once every interface its signature names is done: before, it may still become a function type
                // (callSignatureOnlyType), and a function made for the interface would not be one of it
                auto methodType = onlyCallSignature ? interfaceInfo->methods.front().funcType : mlir_ts::FunctionType();
                auto namesUndone = [&](mlir::Type type) {
                    auto namedType = dyn_cast<mlir_ts::InterfaceType>(type);
                    auto named = namedType ? getInterfaceInfoByFullName(namedType.getName().getValue()) : InterfaceInfo::TypePtr();
                    return named && !named->membersResolved;
                };
                if (onlyCallSignature && (!interfaceInfo->membersResolved
                                          || llvm::any_of(methodType.getInputs(), namesUndone)
                                          || llvm::any_of(methodType.getResults(), namesUndone)
                                          || callSignatureOnlyType(interfaceInfo)))
                {
                    onlyCallSignature = false;
                }

                if (onlyCallSignature && llvm::any_of(interfaceInfo->fields, [](auto &field) { return !field.id || !field.type; }))
                {
                    onlyCallSignature = false;
                }

                if (onlyCallSignature)
                {
                    auto callType = mlir_ts::HybridFunctionType::get(builder.getContext(), methodType.getInputs().drop_front(),
                                                                     methodType.getResults(), methodType.isVarArg());
                    auto callValue = cast(location, callType, value, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(callValue)
                    SmallVector<mlir_ts::FieldInfo> callFields{{MLIRHelper::TupleFieldName(CALL_FIELD_NAME, builder.getContext()),
                                                                callType, false, mlir_ts::AccessLevel::Public}};
                    SmallVector<mlir::Value> callFieldValues{V(callValue)};
                    for (auto &field : interfaceInfo->fields)
                    {
                        auto fieldValue = absentFieldValue(location, field.type, genContext);
                        if (!fieldValue)
                        {
                            fieldValue = builder.create<mlir_ts::DefaultOp>(location, field.type);
                        }

                        callFields.push_back({field.id, field.type, false, mlir_ts::AccessLevel::Public});
                        callFieldValues.push_back(fieldValue);
                    }

                    auto callObject = builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(callFields), callFieldValues);
                    return cast(location, interfaceType, callObject, genContext);
                }
            }

            // `{ *[Symbol.iterator]() { ... } }` given where an iterator is wanted: iterated, as a class's object is (#2212),
            // and so is an interface's that has one (`interface Col<T> extends Iterable<T> { size: number }`, #3024)
            if (isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::InterfaceType>(valueType)
                && iteratorElementType(interfaceType) && !withScopeHasProperty(interfaceType, SYMBOL_ITERATOR)
                && withScopeHasProperty(valueType, SYMBOL_ITERATOR) && !withScopeHasProperty(valueType, ITERATOR_NEXT))
            {
                if (auto iterated = castIterableToIterator(location, value, valueType, interfaceType, genContext))
                {
                    return *iterated;
                }
            }

            // a generator with no type written given where an iterator is wanted: its return() takes and gives an `any`, the
            // interface's the element, so the interface had none and a loop left early did not close the generator (#2356) -
            // a Generator of a wider type too, `const g: Generator<number | string> = words()` (#3092)
            if (isa<mlir_ts::ObjectType>(valueType) && compileOptions.memoryModel != MemoryModelOwn
                && iteratorElementType(interfaceType) && withScopeHasProperty(valueType, ITERATOR_NEXT)
                && withScopeHasProperty(valueType, "return") && withScopeHasProperty(valueType, GENERATOR_STEP)
                && returnTakesAny(location, value, genContext) && sendsTheSame(location, value, interfaceType, genContext))
            {
                if (auto iterated = castIteratorToIterator(location, value, valueType, interfaceType, genContext))
                {
                    return *iterated;
                }
            }

            // (-mm=own: of another type than the interface's, by a generator that keeps it; of the same type it is the interface's)
            if (isa<mlir_ts::ObjectType>(valueType) && compileOptions.memoryModel == MemoryModelOwn
                && withScopeHasProperty(valueType, GENERATOR_STEP) && iteratorElementType(interfaceType)
                && givesAnotherElement(location, value, interfaceType, genContext) && sendsTheSame(location, value, interfaceType, genContext))
            {
                if (auto iterated = castIteratorToIterator(location, value, valueType, interfaceType, genContext))
                {
                    return *iterated;
                }
            }

            // A class object is a pointer that may be null (`C | null` is stored as `C`), and null
            // stays null: an interface over a null `this`. The vtable may be read through the object,
            // so it is chosen by a test for null: a null object is seen through the interface's null
            // vtable, whose methods throw (mlirGenNullInterfaceVTable). The interface is built over
            // the object outside the test, so that the ownership passes see it is the object (a view),
            // not a value merged from branches.
            if (auto classType = dyn_cast<mlir_ts::ClassType>(valueType))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                // an instance of a generic interface never made (a type argument that could not be
                // inferred: `inject<T>(t: AbstractType<T>)` given a class) - read through null before
                if (!interfaceInfo)
                {
                    if (!genContext.allowPartialResolve)
                    {
                        emitError(location) << TSLANG_CODE(20354) << "type '" << to_print(valueType) << "' can't be cast to interface '"
                                            << to_print(interfaceType) << "': the interface is not declared";
                    }

                    return mlir::failure();
                }

                // a Set or a Map given where an iterator is wanted (`Iterable<T>`: an object with `next`, as the default
                // library declares it): iterated by a generator over it, as an array is (#1632; under -mm=own too, one that
                // borrows it, #2854)
                if (auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    classInfo && !value.getDefiningOp<mlir_ts::ClassRefOp>()
                    && classInfo->getImplementIndex(interfaceType.getName().getValue()) < 0 && iteratorElementType(interfaceType)
                    // (not one that has more, `interface Col<T> extends Iterable<T> { size: number }`: what iterates it has no `size`)
                    && (interfaceInfo->extends.empty() || (interfaceInfo->fields.empty() && interfaceInfo->methods.empty()
                                                           && interfaceInfo->accessors.empty()))
                    && withScopeHasProperty(classType, SYMBOL_ITERATOR))
                {
                    if (auto iterated = castIterableToIterator(location, value, classType, interfaceType, genContext))
                    {
                        return *iterated;
                    }
                }

                // the class itself (`const c: Constructor<A> = A`, `interface Constructor<T> { new (...args: any[]): T }`):
                // an interface is made over an object, and the class reference is none ("failed to legalize operation
                // 'ts.ClassRef'"). Its type is `typeof A`, or a constructor type (`new (...args: any[]) => A`).
                if (value.getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    // ...but an interface of a construct signature only (`interface PtCtor { new (x: number): Pt }`,
                    // TSLANG 139) is made over an object of one field, `new`: the class's constructor called as `new
                    // P(...)` calls it (generatingStaticNewCtorForClass), as a type literal's construct signature is given
                    // the class (castClassToTuple). Its P is made the interface's Pt as the object is cast to it
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    auto onlyConstructSignature = interfaceInfo->hasNew && interfaceInfo->fields.empty()
                        && interfaceInfo->accessors.empty() && interfaceInfo->indexes.empty() && interfaceInfo->extends.empty()
                        && interfaceInfo->methods.size() == 1 && interfaceInfo->methods.front().name == NEW_CTOR_METHOD_NAME;
                    auto constructorMethod = classInfo ? classInfo->findMethod(CONSTRUCTOR_NAME) : nullptr;
                    auto memberResultType = onlyConstructSignature
                        ? mth.getReturnTypeFromFuncRef(interfaceInfo->methods.front().funcType) : mlir::Type();
                    if (onlyConstructSignature && classInfo && !classInfo->isAbstract && constructorMethod && memberResultType)
                    {
                        // (the object it makes is returned as the signature's result, `Pt`: one returning a P was "can't
                        // assign '(p0: number) => P' to '(p0: number) => Pt'")
                        auto wrapperType = getFunctionType(constructorMethod->funcType.getInputs().slice(1) /*no this*/,
                                                           {memberResultType}, constructorMethod->funcType.isVarArg());
                        auto wrapperName = generateSynthMethodToCallNewCtor(location, classInfo, interfaceInfo->fullName, 0,
                                                                            wrapperType, 0, genContext);
                        if (wrapperName.empty())
                        {
                            return mlir::failure();
                        }

                        mlir::Value newCtorValue = builder.create<mlir_ts::SymbolRefOp>(
                            location, wrapperType, mlir::FlatSymbolRefAttr::get(builder.getContext(), wrapperName));
                        SmallVector<mlir_ts::FieldInfo> ctorFields{{MLIRHelper::TupleFieldName(NEW_CTOR_METHOD_NAME, builder.getContext()),
                                                                    newCtorValue.getType(), false, mlir_ts::AccessLevel::Public}};
                        auto ctorObject = builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(ctorFields),
                                                                                 mlir::ValueRange{newCtorValue});
                        return cast(location, interfaceType, ctorObject, genContext);
                    }

                    // (said in a discovery pass too: the statement fails there, and is not made again)
                    emitError(location) << TSLANG_CODE(20355) << "the class '" << to_print(valueType) << "' itself can't be given as interface '"
                                        << to_print(interfaceType) << "': give it an instance, or declare it as `typeof "
                                        << to_print(valueType) << "` or as a constructor type (`new (...args: any[]) => "
                                        << to_print(valueType) << "`)";
                    return mlir::failure();
                }

                auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                auto isNotNull = builder.create<mlir_ts::LogicalBinaryOp>(
                    location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::ExclamationEqualsEqualsToken), value, nullValue);

                auto vtableType = mth.getInterfaceVTableType(interfaceType);
                MLIRCodeLogicHelper mclh(builder, location, compileOptions);
                auto interfaceVTable = mclh.conditionalValue(isNotNull,
                    [&]() -> ValueOrLogicalResult {
                        auto classVTable = mlirGenClassInterfaceVTable(location, value, classType, interfaceType, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(classVTable)
                        if (V(classVTable).getType() == vtableType)
                        {
                            return classVTable;
                        }

                        return V(builder.create<mlir_ts::CastOp>(location, vtableType, V(classVTable)));
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        // null, as the ownership passes know it, naming the null vtable the lowering puts in
                        return mlirGenNullInterfaceVTableCast(location, vtableType, interfaceInfo, genContext);
                    });
                EXIT_IF_FAILED_OR_NO_VALUE(interfaceVTable)

                auto newInterface = builder.create<mlir_ts::NewInterfaceOp>(
                    location, mlir::TypeRange{interfaceType}, value, V(interfaceVTable));
                return V(newInterface);
            }

            // a @final interface is made only from a class object (above) or null: an object
            // literal, another interface's value or an `any` would bring a vtable that is not one
            // of those the module made for it
            if (!genContext.allowPartialResolve
                && (isa<mlir_ts::ConstTupleType, mlir_ts::TupleType, mlir_ts::ObjectType, mlir_ts::AnyType,
                        mlir_ts::UnknownType, mlir_ts::OpaqueType>(valueType)
                    || (isa<mlir_ts::InterfaceType>(valueType) && valueType != type)))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                if (interfaceInfo && interfaceInfo->isFinal)
                {
                    emitError(location) << TSLANG_CODE(20356) << "type '" << to_print(valueType) << "' can't be cast to @" FINAL_DECORATOR
                                        << " interface '" << interfaceInfo->name << "': only a class object can";
                    return mlir::failure();
                }
            }

            // tuple to interface
            if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(valueType))
            {
                return castTupleToInterface(location, value, constTupleType, interfaceType, genContext);
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(valueType))
            {
                return castTupleToInterface(location, value, tupleType, interfaceType, genContext);
            }

            // object to interface
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(valueType))
            {
                return castObjectToInterface(location, value, objectType, interfaceType, genContext);
            }

            if (auto srcInterfaceType = dyn_cast<mlir_ts::InterfaceType>(valueType))
            {
                return castInterfaceToInterface(location, value, srcInterfaceType, interfaceType, genContext);
            }

            // An `any` holds no interface's name, only its kind: what it holds was read as the
            // interface's (this, vtable) pair, and a class object, or an interface value made for
            // another interface (`<Holder><any>runner`), was called through garbage.
            if (isa<mlir_ts::AnyType>(valueType) && !genContext.allowPartialResolve)
            {
                if (auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue()))
                {
                    return castAnyToInterface(location, interfaceType, interfaceInfo, value, genContext);
                }
            }

            // `J | null` or `C | null` (a `J | undefined` given to `I | undefined` gets here too) is stored
            // as its one member, null a null pointer in it: this is the cast of that member. A plain cast
            // kept J's vtable for I, and lowering could not make a class pointer an interface.
            if (auto srcUnionType = dyn_cast<mlir_ts::UnionType>(valueType))
            {
                mlir::Type srcBaseType;
                if (!mth.isUnionTypeNeedsTag(location, srcUnionType, srcBaseType)
                    && isa_and_nonnull<mlir_ts::ClassType, mlir_ts::InterfaceType>(srcBaseType))
                {
                    auto member = builder.create<mlir_ts::GetValueFromUnionOp>(location, srcBaseType, value);
                    return cast(location, interfaceType, member, genContext);
                }
            }

            // A number, string, boolean or array has no fields an interface's members could be read
            // from: passed for an `{ kind: number }` it compiled, without a word, to a cast that
            // lowering could not make, and the callee read garbage. An interface without members
            // takes any value, as in TypeScript.
            auto baseValueType = mth.stripLiteralType(valueType);

            // an array or a string given where an iterator is wanted (`Iterable<T>`, `Generator<T>`: an object
            // with `next`, as the default library declares them) is iterated by a generator over its elements
            if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::StringType>(baseValueType))
            {
                if (auto iterated = castIterableToIterator(location, value, baseValueType, interfaceType, genContext))
                {
                    return *iterated;
                }
            }

            // ...and one given where only a length is wanted, `{ length: number }`: an object that reads it (#2302)
            if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::StringType>(baseValueType))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                if (interfaceInfo && interfaceInfo->fields.size() == 1 && interfaceInfo->getVTableSize() == 1
                    && interfaceInfo->fields.front().id == MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, builder.getContext())
                    && mth.isNumericType(interfaceInfo->fields.front().type))
                {
                    return castLengthToInterface(location, value, baseValueType, interfaceType, genContext);
                }
            }

            if (baseValueType.isIntOrIndexOrFloat()
                || isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::CharType,
                       mlir_ts::BigIntType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(baseValueType))
            {
                auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                if (interfaceInfo && interfaceInfo->getVTableSize() > 0)
                {
                    emitError(location) << TSLANG_CODE(20357) << "type '" << to_print(baseValueType) << "' can't be cast to interface '"
                                        << to_print(interfaceType) << "': it has none of the interface's members";
                    return mlir::failure();
                }
            }
        }

        return std::nullopt;
    }

    // `["a", [1, 2]] as HasLen[]` of `interface HasLen { length: number }`: an object of a class that holds the string or the
    // array and has its length
    ValueOrLogicalResult MLIRGenImpl::castLengthToInterface(mlir::Location location, mlir::Value value, mlir::Type baseValueType,
        mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto heldType = isa<mlir_ts::StringType>(baseValueType) ? mlir::Type(getStringType())
            : isa<mlir_ts::ConstArrayType>(baseValueType)
                ? mlir::Type(getArrayType(mlir::cast<mlir_ts::ConstArrayType>(baseValueType).getElementType()))
                : baseValueType;
        CAST_A(held, location, heldType, value, genContext);

        auto funcRef = resolveIdentifier(location, ".length_of", genContext);
        if (!funcRef)
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            // (`__ValueLength`, not `__LengthOf`: parsePartialStatements says which names a helper can't have)
            std::string src = "class __ValueLength<T> {\n"
                              "v: T;\n"
                              "constructor(v: T) { this.v = v; }\n"
                              "get length(): number { return this.v.length; }\n"
                              "}\n"
                              "function __length_of<T, I>(v: T): I { return <I>new __ValueLength<T>(v); }\n";
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return mlir::failure();
            }

            funcRef = resolveIdentifier(location, ".length_of", genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext lengthGenContext(genContext);
        lengthGenContext.typeAliasMap.insert_or_assign(".LENGTH_T", heldType);
        lengthGenContext.typeAliasMap.insert_or_assign(".LENGTH_I", interfaceType);
        NodeArray<TypeNode> typeArguments;
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".LENGTH_T")).as<Node>()));
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".LENGTH_I")).as<Node>()));
        SmallVector<mlir::Value, 4> operands{held};
        return mlirGenCallExpression(location, funcRef, typeArguments, operands, lengthGenContext);
    }

    // `sum([1.5, 2])` of `sum(v: Iterable<number>)`, `cat("abc")` of `cat(v: Iterable<string>)`: the interface is
    // an iterator - it has `next`, whose result's `value` is its element - and an array or a string has none of
    // its members. A generator over the elements, made here from source once a module (`__array_values`,
    // `__string_values`), is: its elements are cast to the interface's element type as they are given (`s32`
    // to `number`). Under -mm=own it iterates a copy of the array, which it owns (USER DECISION 2026-11-21): a
    // generator borrowing the array would have to hold the borrow for as long as it lives, which -mm=own can't say -
    // `sum(a)` was "a value takes a second reference". (An array of objects, which can't be copied, stays refused.)
    // The element of an iterator interface (an object with `next`): the `value` of what its `next` returns; null when
    // it is none
    mlir::Type MLIRGenImpl::iteratorElementType(mlir_ts::InterfaceType interfaceType)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        if (!interfaceInfo)
        {
            return mlir::Type();
        }

        mlir::Type nextType;
        if (auto *field = interfaceInfo->findField(builder.getStringAttr("next")))
        {
            nextType = field->type;
        }
        else if (auto *method = interfaceInfo->findMethod("next"))
        {
            nextType = method->funcType;
        }

        auto nextFuncType = dyn_cast_or_null<mlir_ts::FunctionType>(nextType);
        if (!nextFuncType || nextFuncType.getNumResults() != 1)
        {
            return mlir::Type();
        }

        mlir::Type elementType;
        llvm::SmallVector<mlir_ts::FieldInfo> resultFields;
        // (`IterateResult<U>` of an interface made while a generic class is stays a reference to the alias, #2230)
        auto resultType = nextFuncType.getResult(0);
        if (auto typeReference = dyn_cast<mlir_ts::TypeReferenceType>(resultType))
        {
            GenContext typeGenContext{};
            auto expanded = getTypeByTypeReference(mlir::UnknownLoc::get(builder.getContext()), typeReference, typeGenContext);
            if (!expanded)
            {
                return mlir::Type();
            }

            resultType = expanded;
        }

        if (mlir::succeeded(mth.getFields(resultType, resultFields)))
        {
            for (auto &field : resultFields)
            {
                if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id); name && name.getValue() == "value")
                {
                    elementType = field.type;
                }
            }
        }

        return elementType;
    }

    bool MLIRGenImpl::isIteratorGivenAs(mlir::Type given, mlir::Type wanted)
    {
        auto wantedInterface = dyn_cast_or_null<mlir_ts::InterfaceType>(wanted);
        auto wantedElement = wantedInterface ? iteratorElementType(wantedInterface) : mlir::Type();
        if (!wantedElement || !given)
        {
            return false;
        }

        mlir::Type element;
        if (auto givenInterface = dyn_cast<mlir_ts::InterfaceType>(given))
        {
            element = iteratorElementType(givenInterface);
        }
        else
        {
            auto memberOf = [&](mlir::Type type, StringRef name) -> mlir::Type {
                llvm::SmallVector<mlir_ts::FieldInfo> fields;
                if (type && isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType>(type) && mlir::succeeded(mth.getFields(type, fields)))
                {
                    for (auto &field : fields)
                    {
                        if (auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id); fieldName && fieldName.getValue() == name)
                        {
                            return field.type;
                        }
                    }
                }

                return mlir::Type();
            };

            auto nextType = memberOf(given, ITERATOR_NEXT);
            element = nextType && mth.isAnyFunctionType(nextType) ? memberOf(mth.getReturnTypeFromFuncRef(nextType), "value") : mlir::Type();
        }

        return element && (element == wantedElement || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(wantedElement)
                           || mth.isOneOfResults(element, wantedElement));
    }

    // `const u: Box<unknown> = b` of a `b: Box<string>`: a string is not held as an `unknown` is, so what reads the one can't read the
    // other (it crashed, #3014). Given instead is an object that reads and writes the members of the one it is made of, converted:
    // a class made from source, once for the members' names. No value where there is no such class
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castInterfaceByView(mlir::Location location, mlir::Value value,
        const InterfaceInfo::TypePtr &srcInterfaceInfo, mlir_ts::InterfaceType srcInterfaceType,
        const InterfaceInfo::TypePtr &interfaceInfo, mlir_ts::InterfaceType interfaceType, const GenContext &genContext, bool assertsOptionals)
    {
        // (own frees what a getter gives where it is read)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            return std::nullopt;
        }

        std::string members;
        SmallVector<std::pair<std::string, mlir::Type>> types{{"S", srcInterfaceType}, {"I", interfaceType}};
        auto nameOfType = [&](mlir::Type type) {
            types.push_back({"T" + std::to_string(types.size()), type});
            return types.back().first;
        };
        auto isIdentifier = [](StringRef name) {
            return !name.empty() && !isDigit(name.front()) && llvm::all_of(name, [](char c) { return isAlnum(c) || c == '_' || c == '$'; });
        };

        // (a string is no number, nor is an `any` known to be one: what TypeScript refuses stays the error it was)
        std::function<bool(mlir::Type, mlir::Type)> isGiven = [&](mlir::Type from, mlir::Type to) {
            if (from == to || !from || !to || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(to))
            {
                return true;
            }

            if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(from) || (isa<mlir_ts::OptionalType>(from) && !isa<mlir_ts::OptionalType>(to)))
            {
                return false;
            }

            auto fromValue = mth.stripLiteralType(mth.stripOptionalType(from));
            auto toValue = mth.stripLiteralType(mth.stripOptionalType(to));
            if (mth.isAnyFunctionType(fromValue) != mth.isAnyFunctionType(toValue))
            {
                return isa<mlir_ts::UnionType>(toValue);
            }

            if (mth.isAnyFunctionType(toValue))
            {
                auto fromInputs = mth.getParamsFromFuncRef(fromValue);
                auto toInputs = mth.getParamsFromFuncRef(toValue);
                return fromInputs.size() == toInputs.size()
                    && llvm::all_of(llvm::zip(fromInputs, toInputs), [&](auto pair) { return isGiven(std::get<1>(pair), std::get<0>(pair)); })
                    && isGiven(mth.getReturnTypeFromFuncRef(fromValue), mth.getReturnTypeFromFuncRef(toValue));
            }

            if (mth.isNumericType(toValue))
            {
                return mth.isNumericType(fromValue);
            }

            return !isa<mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::BigIntType>(toValue) || fromValue == toValue;
        };
        std::function<bool(const InterfaceInfo::TypePtr &)> add = [&](const InterfaceInfo::TypePtr &info) {
            for (auto &extent : info->extends)
            {
                if (!add(std::get<1>(extent)))
                {
                    return false;
                }
            }

            for (auto &method : info->methods)
            {
                auto srcOffset = 0;
                auto *srcMethod = srcInterfaceInfo->findMethod(method.name, srcOffset);
                if (!srcMethod || method.isConditional || srcMethod->isConditional || method.genericSignature || !isIdentifier(method.name)
                    || method.funcType.isVarArg() || srcMethod->funcType.isVarArg()
                    || srcMethod->funcType.getNumInputs() > method.funcType.getNumInputs()
                    || (srcMethod->funcType.getNumResults() > 0 && method.funcType.getNumResults() > 0
                        && !isa<mlir_ts::VoidType>(method.funcType.getResult(0))
                        && !isGiven(srcMethod->funcType.getResult(0), method.funcType.getResult(0))))
                {
                    return false;
                }

                std::string parameters;
                std::string arguments;
                for (auto [index, input] : enumerate(method.funcType.getInputs().drop_front()))
                {
                    auto name = "a" + std::to_string(index);
                    parameters += (index ? ", " : "") + name + ": " + nameOfType(input);
                    if (index + 1 < srcMethod->funcType.getNumInputs())
                    {
                        arguments += (index ? std::string(", <") : std::string("<")) + nameOfType(srcMethod->funcType.getInput(index + 1)) + ">" + name;
                    }
                }

                auto givesValue = method.funcType.getNumResults() > 0 && !mth.isNoneType(method.funcType.getResult(0))
                                  && !isa<mlir_ts::VoidType>(method.funcType.getResult(0));
                auto resultName = givesValue ? nameOfType(method.funcType.getResult(0)) : std::string("void");
                members += method.name + "(" + parameters + "): " + resultName + " { "
                           + (givesValue ? "return <" + resultName + ">this.held__." : std::string("this.held__.")) + method.name
                           + "(" + arguments + "); }\n";
            }

            for (auto &field : info->fields)
            {
                auto fieldName = dyn_cast<mlir::StringAttr>(field.id);
                auto *srcField = srcInterfaceInfo->findField(field.id);
                auto isAsserted = srcField && srcField->isConditional && !field.isConditional;
                if (!fieldName || !srcField || (isAsserted && !assertsOptionals) || !isIdentifier(fieldName.getValue())
                    || !isGiven(srcField->type, field.type))
                {
                    return false;
                }

                auto name = fieldName.getValue().str();
                // (`o?: T`: `undefined` where the one it reads has none, #3025)
                if (field.isConditional)
                {
                    auto type = nameOfType(mth.stripOptionalType(field.type));
                    auto optionalType = nameOfType(getOptionalType(field.type));
                    auto srcType = nameOfType(mth.stripOptionalType(srcField->type));
                    members += "get " + name + "(): " + optionalType + " { const h = this.held__." + name
                               + "; if (h === undefined) return undefined; return <" + type + "><" + srcType + ">h; }\n"
                               + "set " + name + "(v: " + optionalType + ") { "
                               + (srcField->isConditional ? "if (v === undefined) this.held__." + name + " = undefined; else " : std::string())
                               + "this.held__." + name + " = <" + srcType + ">v; }\n";
                    continue;
                }

                auto type = nameOfType(field.type);
                auto srcType = nameOfType(srcField->type);
                members += "get " + name + "(): " + type + " { return <" + type + ">this.held__." + name + (isAsserted ? "!" : "") + "; }\n"
                           + "set " + name + "(v: " + type + ") { this.held__." + name + " = <" + srcType + ">v; }\n";
            }

            return true;
        };
        if (!add(interfaceInfo))
        {
            return std::nullopt;
        }

        auto id = llvm::utohexstr(llvm::xxh3_64bits(members));
        auto funcName = ".interface_view" + id;
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            std::string parameters;
            for (auto &[name, type] : types)
            {
                parameters += (parameters.empty() ? "" : ", ") + name;
            }

            auto src = "class __InterfaceView" + id + "<" + parameters + "> {\nheld__: S;\nconstructor(held: S) { this.held__ = held; }\n" + members + "}\n"
                       + "function __interface_view" + id + "<" + parameters + ">(g: S): I { return <I>new __InterfaceView" + id + "<" + parameters + ">(g); }\n";
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
            if (!funcRef)
            {
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext viewGenContext(genContext);
        viewGenContext.clearReceiverTypes();
        NodeArray<TypeNode> typeArguments;
        for (auto &[name, type] : types)
        {
            auto alias = ".VIEW_" + name;
            viewGenContext.typeAliasMap.insert_or_assign(alias, type);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
        }

        SmallVector<mlir::Value, 4> operands{value};
        auto result = mlirGenCallExpression(location, funcRef, typeArguments, operands, viewGenContext);
        if (result.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        return result;
    }

    // is it `return(value: any)`, a generator's with no type written? (one of a `Generator<T>` takes a T)
    bool MLIRGenImpl::returnTakesAny(mlir::Location location, mlir::Value iterator, const GenContext &genContext)
    {
        auto parameters = mth.getParamsFromFuncRef(evaluateProperty(location, iterator, "return", genContext));
        return !parameters.empty() && isa<mlir_ts::AnyType>(parameters.back());
    }

    // what next() of an iterator takes, `value?: TNext`: none where it takes nothing
    mlir::Type MLIRGenImpl::sentToIterator(mlir::Type nextType)
    {
        auto parameters = nextType ? mth.getParamsFromFuncRef(nextType) : ArrayRef<mlir::Type>();
        return !parameters.empty() && !isa<mlir_ts::OpaqueType, mlir_ts::ObjectType>(parameters.back()) ? mth.stripOptionalType(parameters.back())
                                                                                                        : mlir::Type();
    }

    mlir::Type MLIRGenImpl::sentToIterator(mlir_ts::InterfaceType interfaceType)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        auto *field = interfaceInfo ? interfaceInfo->findField(builder.getStringAttr(ITERATOR_NEXT)) : nullptr;
        return field ? sentToIterator(field->type) : mlir::Type();
    }

    // does a generator's object give another type than the interface's T, `yield "b"` for a `Generator<number | string>`?
    bool MLIRGenImpl::givesAnotherElement(mlir::Location location, mlir::Value generator, mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto wantedType = iteratorElementType(interfaceType);
        auto next = evaluateProperty(location, generator, ITERATOR_NEXT, genContext);
        auto resultType = next ? mth.getReturnTypeFromFuncRef(next) : mlir::Type();
        auto givenType = resultType ? mth.getFieldTypeByFieldName(resultType, MLIRHelper::TupleFieldName("value", builder.getContext())) : mlir::Type();
        return wantedType && givenType && mth.stripLiteralType(givenType) != mth.stripLiteralType(wantedType);
    }

    // can a generator's object be seen as the interface with nothing sent lost: its next() takes nothing, or the same?
    bool MLIRGenImpl::sendsTheSame(mlir::Location location, mlir::Value generator, mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto next = evaluateProperty(location, generator, ITERATOR_NEXT, genContext);
        auto sentType = sentToIterator(next);
        return !sentType || sentType == sentToIterator(interfaceType);
    }

    // `sum(g)` of `sum(v: Iterable<number>)` and a `g: Generator<number, void, number>`: its `next` takes a value,
    // `(value?: number) =>`, the Iterable's none, `() =>` - one function type can't be read as the other (wasm's
    // "function signature mismatch"; natively a yield read a value never given). A generator over its values is
    // given instead, as for an array (castIterableToIterator): `__iterator_values`, made from source once a module.
    // Under -mm=own it keeps the iterator it is given, as a generator over a copy of an array keeps that copy.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castIteratorToIterator(mlir::Location location, mlir::Value value,
        mlir::Type srcType, mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto srcInterfaceType = dyn_cast<mlir_ts::InterfaceType>(srcType);
        auto elementType = iteratorElementType(interfaceType);
        if (!elementType || (srcInterfaceType && !iteratorElementType(srcInterfaceType)))
        {
            return std::nullopt;
        }

        // info, we add "_" extra as scanner append "_" in front of "__";
        // one left early is closed by its return(), which closes the Generator it reads: an object of the two, not a
        // generator, which would have to be resumed to do so (#2106). (Under -mm=own by its __close(), which takes no value to keep)
        auto closes = [&](mlir_ts::InterfaceType type, StringRef name = "return") {
            auto interfaceInfo = getInterfaceInfoByFullName(type.getName().getValue());
            return interfaceInfo && interfaceInfo->findField(builder.getStringAttr(name));
        };
        auto closing = compileOptions.memoryModel != MemoryModelOwn && (!srcInterfaceType || closes(srcInterfaceType))
                       && closes(interfaceType);
        // (a generator with no type written, an object: its return() takes an `any`, #2356)
        auto closingObject = closing && !srcInterfaceType;
        auto ownObject = compileOptions.memoryModel == MemoryModelOwn && !srcInterfaceType;
        // (one with a `finally` to run has a __close())
        auto closingOwnObject = ownObject && withScopeHasProperty(srcType, GENERATOR_CLOSE_NAME);
        if (!closing && !srcInterfaceType && !ownObject)
        {
            return std::nullopt;
        }

        // (what next() is given is handed on to the one it reads, where both take the same; throw() is where it has one)
        mlir::Type sentType;
        if (closing)
        {
            auto givenType = srcInterfaceType ? sentToIterator(srcInterfaceType) : sentToIterator(evaluateProperty(location, value, ITERATOR_NEXT, genContext));
            sentType = givenType && givenType == sentToIterator(interfaceType) ? givenType : mlir::Type();
        }

        auto throwing = closing && closes(interfaceType, "throw") && (!srcInterfaceType || closes(srcInterfaceType, "throw"));
        auto closingOwn = compileOptions.memoryModel == MemoryModelOwn && srcInterfaceType
                          && closes(srcInterfaceType, GENERATOR_CLOSE_NAME) && closes(interfaceType, GENERATOR_CLOSE_NAME);
        auto closingName = std::string(closingObject ? "object_" : "") + "iterator_values_closing" + (sentType ? "_sent" : "") + (throwing ? "_thrown" : "");
        auto funcName = closingOwnObject ? std::string(".object_iterator_values_closed") : closingOwn ? std::string(".iterator_values_closed") : closing ? "." + closingName : std::string(".iterator_values");
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            // (a while over next(), not a for...of: under -mm=own the for...of's read of the kept iterator was "a
            // value that borrows a field ... may be released" across the yield)
            std::string src = closing
                            ? "function __" + closingName + "<T, S, I" + (sentType ? ", N" : "") + ">(g: S): I {\n"
                              "return <I>{\n"
                              "next: (" + (sentType ? "x?: N" : "") + "): { value: T, done: boolean } => { const r = g.next(" + (sentType ? "x" : "")
                              + "); return { value: <T>r.value, done: r.done }; },\n"
                              + (!throwing ? ""
                                 : closingObject ? "throw: (e: any): { value: T, done: boolean } => { const r = g.throw(e); return { value: <T>r.value, done: r.done }; },\n"
                                 : "throw: (e: any): { value: T, done: boolean } => { const r = g.throw?.(e); if (r === undefined) throw e; "
                                   "return { value: <T>r.value, done: r.done }; },\n")
                              + "return: (v?: T): { value: T, done: boolean } => { "
                              + (closingObject ? "g.return(<any>v);" : "g.return?.(<T>v);")
                              + " return { value: <T>v, done: true }; }\n"
                              "};\n"
                              "}\n"
                            : closingOwn || closingOwnObject ? std::string("@keeps(\"g\")\n")
                              + (closingOwnObject ? "function* __object_iterator_values_closed<T, S, I>(g: S): I {\n"
                                                  : "function* __iterator_values_closed<T, S, I>(g: S): I {\n") +
                              "let left = true;\n"
                              "try {\n"
                              "while (true) {\n"
                              "const r = g.next();\n"
                              "if (r.done) { left = false; break; }\n"
                              "const v: T = <T>r.value;\nyield v;\n"
                              "}\n"
                              "} finally { if (left) g[\"__close\"]" + (closingOwnObject ? "" : "?.") + "(); }\n"
                              "}\n"
                            : "@keeps(\"g\")\n"
                              "function* __iterator_values<T, S, I>(g: S): I {\n"
                              "while (true) {\n"
                              "const r = g.next();\n"
                              "if (r.done) break;\n"
                              "const v: T = <T>r.value;\nyield v;\n"
                              "}\n"
                              "}\n";
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
            if (!funcRef)
            {
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext iterGenContext(genContext);
        NodeArray<TypeNode> typeArguments;
        iterGenContext.typeAliasMap.insert_or_assign(".ITER_T", elementType);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_T")).as<Node>()));
        iterGenContext.typeAliasMap.insert_or_assign(".ITER_S", srcType);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_S")).as<Node>()));
        iterGenContext.typeAliasMap.insert_or_assign(".ITER_I", interfaceType);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_I")).as<Node>()));
        if (sentType)
        {
            iterGenContext.typeAliasMap.insert_or_assign(".ITER_N", sentType);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_N")).as<Node>()));
        }

        SmallVector<mlir::Value, 4> operands{value};
        auto generator = mlirGenCallExpression(location, funcRef, typeArguments, operands, iterGenContext);
        if (generator.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        return cast(location, interfaceType, V(generator), genContext);
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castIterableToIterator(mlir::Location location, mlir::Value value,
        mlir::Type baseValueType, mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        // the element: the `value` of what `next` returns
        auto elementType = iteratorElementType(interfaceType);
        if (!elementType)
        {
            return std::nullopt;
        }

        auto isString = isa<mlir_ts::StringType>(baseValueType);
        auto isClass = isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::InterfaceType>(baseValueType);
        auto ownModel = compileOptions.memoryModel == MemoryModelOwn;
        auto ownsCopy = !isString && ownModel;
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = isClass ? (ownModel ? ".iterable_values_lent" : ".iterable_values") : isString ? (ownModel ? ".string_values_owned" : ".string_values")
                                 : ownsCopy ? ".array_values_owned" : ".array_values";
        // one with a return() is another function than one without; and so is one of a source that has a return(), a generator
        // with a `try`, which is called where the reading ends early (#2356)
        auto closes = false;
        auto closesSource = false;
        std::string closingSuffix;
        if (!ownModel)
        {
            auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            closes = interfaceInfo && interfaceInfo->findField(builder.getStringAttr("return"));
            closesSource = closes && isClass && !!evaluateProperty(location, value, "return", genContext);
            closingSuffix = closesSource ? "_closing_source" : closes ? "_closing" : "";
        }

        auto funcFullName = funcName + closingSuffix;
        auto funcRef = resolveIdentifier(location, funcFullName, genContext);
        if (!funcRef)
        {
            // An Iterable is read from its start by each `for...of` and spread of it, and the library's is an object with
            // `next`: when it has given its last value, or is left early, the next read of it starts again (`[...i], [...i]`
            // had nothing the second time, #2287). Not under -mm=own, whose generator lends or keeps what it reads
            auto againSource = [&](std::string name, std::string parameters, std::string arguments, std::string type) {
                name += closingSuffix;
                return "function __" + name + parameters + "(c: " + type + "): I {\n"
                       "let g = __" + name + "_once" + arguments + "(c);\n"
                       "return <I>{\n"
                       "next: (): { value: T, done: boolean } => {\n"
                       "const r = g.next();\n"
                       "if (r.done) g = __" + name + "_once" + arguments + "(c);\n"
                       "return { value: <T>r.value, done: r.done };\n"
                       "}" + (closes ? ",\nreturn: (v?: T): { value: T, done: boolean } => {\n"
                                       + std::string(closesSource ? "g.return(<any>v);\n" : "") +
                                       "g = __" + name + "_once" + arguments + "(c);\n"
                                       "return { value: <T>v, done: true };\n"
                                       "}\n" : "\n") +
                       "};\n"
                       "}\n";
            };
            // under -mm=own declared to return the interface (I): there a generator object becomes an interface only
            // at its function's own return ("a value takes a second reference" anywhere else)
            std::string src = isClass && ownModel ? "@borrows(\"c\")\n"
                                        "function* __iterable_values_lent<T, C, I>(c: C): I {\n"
                                        "for (const v of c) yield <T>v;\n"
                                        "}\n"
                              : closesSource ? "function* __iterable_values" + closingSuffix + "_once<T, C>(c: C) {\n"
                                        "try { for (const v of c) yield <T>v; } finally { }\n"
                                        "}\n" +
                                        againSource("iterable_values", "<T, C, I>", "<T, C>", "C")
                              : isClass ? "function* __iterable_values" + closingSuffix + "_once<T, C>(c: C) {\n"
                                        "for (const v of c) yield <T>v;\n"
                                        "}\n" +
                                        againSource("iterable_values", "<T, C, I>", "<T, C>", "C")
                              : isString && ownModel ? "@keeps(\"s\")\n"
                                                     "function* __string_values_owned<T, I>(s: string): I {\n"
                                                     "for (const c of s) yield <T><string>c;\n"
                                                     "}\n"
                              : isString ? "@borrows(\"s\")\n"
                                         "function* __string_values" + closingSuffix + "_once<T>(s: string) {\n"
                                         "for (const c of s) yield <T><string>c;\n"
                                         "}\n" +
                                         againSource("string_values", "<T, I>", "<T>", "string")
                              : ownsCopy ? "@keeps(\"c\")\n"
                                           "function* __array_values_of_copy<T, I>(c: T[]): I {\n"
                                           "for (const v of c) yield v;\n"
                                           "}\n"
                                           "function __array_values_owned<T, I>(a: T[]): I {\n"
                                           "const c: T[] = [];\n"
                                           "for (const v of a) c.push(v);\n"
                                           "return __array_values_of_copy<T, I>(c);\n"
                                           "}\n"
                                         : "@borrows(\"a\")\n"
                                           "function* __array_values" + closingSuffix + "_once<T>(a: T[]) {\n"
                                           "for (const v of a) yield v;\n"
                                           "}\n" +
                                           againSource("array_values", "<T, I>", "<T>", "T[]");
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            funcRef = resolveIdentifier(location, funcFullName, genContext);
            if (!funcRef)
            {
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        SmallVector<mlir::Value, 4> operands;
        NodeArray<TypeNode> typeArguments;
        GenContext iterGenContext(genContext);
        if (isString)
        {
            auto stringValue = cast(location, getStringType(), value, genContext);
            if (stringValue.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            operands.push_back(V(stringValue));
        }
        else if (isClass)
        {
            operands.push_back(value);
        }
        else
        {
            // the array of the interface's elements: `s32[]` given to `Iterable<number>` is converted first
            auto arrayValue = cast(location, getArrayType(elementType), value, genContext);
            if (arrayValue.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            auto elements = V(arrayValue);
            operands.push_back(elements);
        }

        // generic, the string one too (its T unused): a function made only in a pass whose module is thrown away
        // (an evaluation, a discovery pass) left a call to nothing; a specialization is made again where it is used
        NodeFactory nf(NodeFactoryFlags::None);
        iterGenContext.typeAliasMap.insert_or_assign(".ITER_T", elementType);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_T")).as<Node>()));
        if (isClass)
        {
            iterGenContext.typeAliasMap.insert_or_assign(".ITER_C", baseValueType);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_C")).as<Node>()));
        }

        {
            iterGenContext.typeAliasMap.insert_or_assign(".ITER_I", interfaceType);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ITER_I")).as<Node>()));
        }

        auto generator = mlirGenCallExpression(location, funcRef, typeArguments, operands, iterGenContext);
        if (generator.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        return cast(location, interfaceType, V(generator), genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenClassInterfaceVTable(mlir::Location location, mlir::Value value, mlir_ts::ClassType classType, mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        // a class still being declared has no info yet
        if (!classInfo)
        {
            return mlir::failure();
        }

        auto implementIndex = classInfo->getImplementIndex(interfaceType.getName().getValue());
        if (implementIndex >= 0)
        {
            auto result = mlirGenPropertyAccessExpression(location, value, VTABLE_NAME, genContext);
            auto vtableAccess = V(result);
            // a class whose vtable field is not made (yet)
            if (!vtableAccess)
            {
                emitError(location) << TSLANG_CODE(20358) << "class '" << classInfo->fullName << "' has no virtual table yet";
                return mlir::failure();
            }

            auto interfaceVirtTableIndex = classInfo->implements[implementIndex].virtualIndex;

            assert(genContext.allowPartialResolve || interfaceVirtTableIndex >= 0);

            return V(builder.create<mlir_ts::VTableOffsetRefOp>(
                location, mth.getInterfaceVTableType(interfaceType), vtableAccess, interfaceVirtTableIndex));
        }

        // create interface vtable from current class
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        // a generic interface's instance never made (see castToInterfaceSpecialCases)
        if (!interfaceInfo)
        {
            if (!genContext.allowPartialResolve)
            {
                emitError(location) << TSLANG_CODE(20359) << "type: " << classType.getName() << " can't be cast to interface "
                                    << interfaceType.getName() << ": the interface is not declared";
            }

            return mlir::failure();
        }

        // known from the discovery pass on, wherever in the module the cast is (castAnyToInterface)
        classInterfaceVTablesCast.insert(interfaceVTableNameForClass(classInfo, interfaceInfo));

        if (auto createdInterfaceVTableForClass =
                mlirGenCreateInterfaceVTableForClass(location, classInfo, interfaceInfo, genContext))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!!"
                                    << "@ created interface:" << V(createdInterfaceVTableForClass) << "\n";);
            return createdInterfaceVTableForClass;
        }

        emitError(location) << TSLANG_CODE(20360) << "type: " << classType.getName() << " missing interface: " << interfaceType.getName();
        return mlir::failure();
    }

    // An interface value keeps the vtable it was made with, laid out for its own interface. Another
    // interface it is cast to reads that vtable by its own slot numbers, which match only when it is the
    // value's interface or one it extends (whose members come first): `interface HasDist { dist }` read
    // `thing`, the first slot of a `Hit { thing; ray; dist }`, and a method slot called whichever method
    // came first. For any other interface the cast carries where each of the target's slots is in the
    // source's vtable, and lowering builds the target's vtable from the value's own one. A slot is copied
    // as it is - a field's offset, a method, a cell, -1 for an absent member - so a member is taken only
    // where both name it alike: a field for a field of the same type, a method for a method. A member the
    // source lacks is absent, as an optional one is: such a cast (`tube = ball`, a Ball having no
    // `length`) was always let through.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castInterfaceToInterface(mlir::Location location, mlir::Value value,
                                                                             mlir_ts::InterfaceType srcInterfaceType,
                                                                             mlir_ts::InterfaceType interfaceType,
                                                                             const GenContext &genContext)
    {
        if (srcInterfaceType == interfaceType || genContext.allowPartialResolve)
        {
            return std::nullopt;
        }

        auto srcInterfaceInfo = getInterfaceInfoByFullName(srcInterfaceType.getName().getValue());
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        if (!srcInterfaceInfo || !interfaceInfo)
        {
            return std::nullopt;
        }

        interfaceCasts.push_back({srcInterfaceInfo, interfaceInfo});

        // a member the target requires and the source does not name: the object the value holds may have it (#2789)
        auto lacksRequired = false;
        SmallVector<int32_t> vtableMap(interfaceInfo->getVTableSize() + INTERFACE_VTABLE_HEADER_SLOTS, -1);
        // the header is the value's, whatever interface it is seen through
        vtableMap[INTERFACE_VTABLE_TYPE_SLOT] = INTERFACE_VTABLE_TYPE_SLOT;
        vtableMap[INTERFACE_VTABLE_INSTANCEOF_SLOT] = INTERFACE_VTABLE_INSTANCEOF_SLOT;

        // the first member the cast can't map, reported only when the vtable can't serve as it is
        mlir::Attribute problemMember;
        StringRef problem;
        auto cannotCast = [&](mlir::Attribute memberId, StringRef reason) {
            if (!problemMember)
            {
                problemMember = memberId;
                problem = reason;
            }
        };

        // ...and one that can't be let through even laid out the same: a member function called with another
        // signature - another number of parameters, or a parameter or result passed otherwise (a `next: (value?:
        // N) =>` called as an Iterable's `next: () =>`, or as a Generator<T>'s `next: (value?: any) =>`: wasm's
        // "function signature mismatch", natively a value never given or read as another; TSLANG 153). Members of
        // other types that are passed alike (an interface for an interface, `mutrec`'s `x: A` and `x: B`, a class,
        // an array, a string, any: a reference each) are read as they always were.
        mlir::Attribute refusedMember;
        std::function<bool(mlir::Type, mlir::Type)> passedAlike = [&](mlir::Type a, mlir::Type b) {
            a = mth.stripLiteralType(a);
            b = mth.stripLiteralType(b);
            if (a == b)
            {
                return true;
            }

            auto srcOptType = dyn_cast<mlir_ts::OptionalType>(a);
            auto optType = dyn_cast<mlir_ts::OptionalType>(b);
            if (srcOptType || optType)
            {
                return srcOptType && optType && passedAlike(srcOptType.getElementType(), optType.getElementType());
            }

            auto srcTupleType = dyn_cast<mlir_ts::TupleType>(a);
            auto tupleType = dyn_cast<mlir_ts::TupleType>(b);
            if (srcTupleType || tupleType)
            {
                if (!srcTupleType || !tupleType || srcTupleType.getFields().size() != tupleType.getFields().size())
                {
                    return false;
                }

                for (auto [srcField, field] : llvm::zip(srcTupleType.getFields(), tupleType.getFields()))
                {
                    if (!passedAlike(srcField.type, field.type))
                    {
                        return false;
                    }
                }

                return true;
            }

            auto isReference = [](mlir::Type t) {
                return isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType, mlir_ts::StringType,
                           mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::ObjectType>(t);
            };
            // (`P<unknown>` of a `P<string>`: a string is no box, and a class no interface, #3014)
            auto kindOf = [](mlir::Type t) {
                return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(t) ? 1 : isa<mlir_ts::InterfaceType>(t) ? 2 : isa<mlir_ts::StringType>(t) ? 3
                    : isa<mlir_ts::ArrayType>(t) ? 4 : 5;
            };
            return isReference(a) && isReference(b) && kindOf(a) == kindOf(b);
        };
        auto otherArity = [&](mlir::Type srcType, mlir::Type type) {
            auto srcFuncType = dyn_cast<mlir_ts::FunctionType>(srcType);
            auto funcType = dyn_cast<mlir_ts::FunctionType>(type);
            if (!srcFuncType || !funcType)
            {
                return false;
            }

            if (srcFuncType.getNumInputs() != funcType.getNumInputs() ||
                srcFuncType.getNumResults() != funcType.getNumResults())
            {
                return true;
            }

            for (auto [srcInput, input] : llvm::zip(srcFuncType.getInputs(), funcType.getInputs()))
            {
                if (!passedAlike(srcInput, input))
                {
                    return true;
                }
            }

            for (auto [srcResult, result] : llvm::zip(srcFuncType.getResults(), funcType.getResults()))
            {
                if (!passedAlike(srcResult, result))
                {
                    return true;
                }
            }

            return false;
        };

        // the slots of the target, in its vtable's order: each `extends` block, then its own methods and
        // fields (InterfaceInfo::getAllMethodsWithVTableOffset)
        std::function<void(InterfaceInfo::TypePtr, int)> mapSlots = [&](InterfaceInfo::TypePtr info, int baseOffset) {
            auto offset = baseOffset;
            for (auto &extent : info->extends)
            {
                mapSlots(std::get<1>(extent), offset);
                offset += std::get<1>(extent)->getVTableSize();
            }

            for (auto &method : info->methods)
            {
                auto slot = method.virtualIndex + baseOffset + INTERFACE_VTABLE_HEADER_SLOTS;
                auto srcOffset = 0;
                if (auto *srcMethod = srcInterfaceInfo->findMethod(method.name, srcOffset))
                {
                    if (srcMethod->funcType != method.funcType)
                    {
                        cannotCast(builder.getStringAttr(method.name), "has another type");
                        if (!refusedMember && otherArity(srcMethod->funcType, method.funcType))
                        {
                            refusedMember = builder.getStringAttr(method.name);
                        }
                    }

                    vtableMap[slot] = srcMethod->virtualIndex + srcOffset + INTERFACE_VTABLE_HEADER_SLOTS;
                }
                else if (srcInterfaceInfo->findField(builder.getStringAttr(method.name)))
                {
                    cannotCast(builder.getStringAttr(method.name), "is a method of one and a field of the other");
                }
                else if (!method.isConditional)
                {
                    lacksRequired = true;
                }
            }

            for (auto &field : info->fields)
            {
                auto slot = field.virtualIndex + baseOffset + INTERFACE_VTABLE_HEADER_SLOTS;
                auto srcOffset = 0;
                if (auto *srcField = srcInterfaceInfo->findField(field.id, srcOffset))
                {
                    // a narrowed field (`type: "bar"` of a base's `"foo" | "bar"`) is read as the wider one
                    if (mth.stripLiteralType(srcField->type) != mth.stripLiteralType(field.type)
                        && !mth.isLiteralOfUntaggedUnion(location, srcField->type, field.type))
                    {
                        cannotCast(field.id, "has another type");
                        auto isBoxed = [](mlir::Type type) { return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type); };
                        auto isInterface = [](mlir::Type type) { return isa<mlir_ts::InterfaceType>(type); };
                        if (!refusedMember && (otherArity(srcField->type, field.type) || isBoxed(srcField->type) != isBoxed(field.type)
                                               || (isInterface(srcField->type) != isInterface(field.type)
                                                   && isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(srcField->type)
                                                   && isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(field.type))))
                        {
                            refusedMember = field.id;
                        }
                    }

                    if (srcField->isConditional && !field.isConditional)
                    {
                        cannotCast(field.id, "is optional");
                    }

                    vtableMap[slot] = srcField->virtualIndex + srcOffset + INTERFACE_VTABLE_HEADER_SLOTS;
                }
                else if (auto fieldName = dyn_cast<mlir::StringAttr>(field.id);
                         fieldName && srcInterfaceInfo->findMethod(fieldName.getValue()))
                {
                    cannotCast(field.id, "is a method of one and a field of the other");
                }
                else if (!field.isConditional)
                {
                    lacksRequired = true;
                }
            }
        };

        mapSlots(interfaceInfo, 0);

        // an interface the source extends, or one laid out the same: the vtable serves as it is - unless a member
        // function of it takes another number of parameters (refusedMember)
        auto laidOutTheSame =
            llvm::all_of(llvm::enumerate(vtableMap), [](auto slot) { return slot.value() == (int32_t)slot.index(); });
        if (laidOutTheSame && refusedMember)
        {
            problemMember = refusedMember;
            problem = "has another type";
        }

        // (an optional member's slot says whether the object has it, which a read of one that is always there does not ask: it crashed,
        // #3122)
        if (problemMember && (!laidOutTheSame || refusedMember || problem == "is optional"))
        {
            // an iterator given as another whose `next` has another type (a Generator's `next(value?)` for an
            // Iterable's `next()`): a generator over its values instead
            if (auto memberName = dyn_cast<mlir::StringAttr>(problemMember);
                memberName && memberName.getValue() == ITERATOR_NEXT && problem == "has another type")
            {
                if (auto iterated = castIteratorToIterator(location, value, srcInterfaceType, interfaceType, genContext))
                {
                    return *iterated;
                }
            }

            auto isOptional = problem == "is optional" && (optionalsAsserted || laidOutTheSame);
            if (problem == "has another type" || isOptional)
            {
                if (auto seen = castInterfaceByView(location, value, srcInterfaceInfo, srcInterfaceType, interfaceInfo, interfaceType, genContext,
                                                    isOptional))
                {
                    return *seen;
                }
            }

            auto diagnostic = emitError(location) << TSLANG_CODE(20361);
            diagnostic << "interface '" << to_print(srcInterfaceType) << "' can't be cast to interface '"
                       << to_print(interfaceType) << "': member ";
            if (auto memberName = dyn_cast<mlir::StringAttr>(problemMember))
            {
                diagnostic << "'" << memberName.getValue() << "' ";
            }
            else
            {
                diagnostic << problemMember << " ";
            }

            diagnostic << problem;
            return mlir::failure();
        }

        if (laidOutTheSame)
        {
            return std::nullopt;
        }

        auto castOp = builder.create<mlir_ts::CastOp>(location, interfaceType, value);
        castOp->setAttr(INTERFACE_VTABLE_MAP_ATTR_NAME, builder.getDenseI32ArrayAttr(vtableMap));
        if (lacksRequired)
        {
            castOp->setAttr(INTERFACE_HELD_VTABLE_ATTR_NAME, heldObjectFunction(
                {"", "", currentNamespace, srcInterfaceInfo, srcInterfaceType, getOpaqueType(), location, interfaceType}));
        }

        return V(castOp);
    }

    // A constant array keeps the element type its literal was built with: `const c = [1, 2]` is a
    // const_array<si32>, and so is `[1, 2]` meeting a union such as `number[] | string`, where no single
    // array type guides the literal. Lowering turns a const array into an array by copying its data as it
    // is, so for another element type (`number[]`) the elements were read with the wrong layout - garbage,
    // with only a warning. Such an array is built here from its elements, each cast to the element type.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castConstArrayToArray(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
        if (!arrayType)
        {
            return std::nullopt;
        }

        auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(valueType);
        if (!constArrayType)
        {
            // a `const c = [1, 2]` read back is already the array its storage widened it to (see
            // processConstRef / adjustLocalVariableType / adjustGlobalVariableType in MLIRGenImpl.h),
            // and may have been changed since: its elements are converted as they are now
            if (auto srcArrayType = dyn_cast<mlir_ts::ArrayType>(valueType))
            {
                return castArrayElementwise(location, arrayType, value, srcArrayType, genContext);
            }

            // a class itself is no array (`g(A)` with `g(x: { new (): A }[])` was "failed to legalize
            // 'ts.ClassRef'")
            if (value.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                emitError(location) << TSLANG_CODE(20362) << "the class '" << to_print(valueType) << "' is not an array: it can't be given for '"
                                    << to_print(type) << "'";
                return ValueOrLogicalResult(mlir::failure());
            }

            return std::nullopt;
        }

        // the same element type needs no conversion - unless the elements are arrays: the cast below
        // copies only the outer data to the heap, and the inner arrays kept pointing at the literal's
        // constant data, so `nested[1].push(4)` reallocated a global and `nested[1][0] = 9` wrote one
        if (constArrayType.getElementType() == arrayType.getElementType()
            && !isa<mlir_ts::ArrayType>(arrayType.getElementType())
            && !MLIRTypeHelper::constTupleHoldsArray(arrayType.getElementType()))
        {
            return std::nullopt;
        }

        auto constOp = value.getDefiningOp<mlir_ts::ConstantOp>();
        auto elementAttrs = constOp ? dyn_cast<mlir::ArrayAttr>(constOp.getValue()) : mlir::ArrayAttr();
        if (!elementAttrs)
        {
            // not a literal: left to the cast below
            return std::nullopt;
        }

        // `[[1, 2]]` holds arrays, kept as nested attributes. Their own elements need the same
        // conversion, so each is made a constant array again and cast here in turn.
        auto sourceElementType = constArrayType.getElementType();
        mlir::Type nestedElementType;
        if (auto nestedArrayType = dyn_cast<mlir_ts::ArrayType>(sourceElementType))
        {
            nestedElementType = nestedArrayType.getElementType();
        }
        else if (auto nestedConstArrayType = dyn_cast<mlir_ts::ConstArrayType>(sourceElementType))
        {
            nestedElementType = nestedConstArrayType.getElementType();
        }

        SmallVector<mlir::Value> elements;
        for (auto elementAttr : elementAttrs)
        {
            mlir::Value element;
            if (auto nestedAttrs = dyn_cast<mlir::ArrayAttr>(elementAttr);
                nestedAttrs && MLIRTypeHelper::constTupleHoldsArray(sourceElementType))
            {
                // a tuple holding an array (`[[1, [2]]]`): rebuilt with copies by its cast (#479)
                element = builder.create<mlir_ts::ConstantOp>(
                    location, mth.convertTupleTypeToConstTupleType(sourceElementType), nestedAttrs);
            }
            else if (auto nestedAttrs = dyn_cast<mlir::ArrayAttr>(elementAttr);
                     nestedAttrs && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(sourceElementType))
            {
                // an object literal (`[{ a: 1 }]` given as `any[]`): its fields are an array attribute
                // too, but it is one element, cast (boxed) as a whole
                element = builder.create<mlir_ts::ConstantOp>(
                    location, mth.convertTupleTypeToConstTupleType(sourceElementType), nestedAttrs);
            }
            else if (auto nestedAttrs = dyn_cast<mlir::ArrayAttr>(elementAttr))
            {
                if (!nestedElementType)
                {
                    return std::nullopt;
                }

                element = builder.create<mlir_ts::ConstantOp>(
                    location, getConstArrayType(nestedElementType, nestedAttrs.size()), nestedAttrs);
            }
            else
            {
                element = builder.create<mlir_ts::ConstantOp>(location, sourceElementType, elementAttr);
            }

            CAST_A(castedElement, location, arrayType.getElementType(), element, genContext);
            elements.push_back(castedElement);
        }

        // the data block about to be filled releases every element when it dies
        mlirGenRetainCaptured(location, elements);

        return V(builder.create<mlir_ts::CreateArrayOp>(location, arrayType, elements));
    }

    // An array of numbers held as `s32` (or another integer or float type) keeps that layout, so it is
    // not shared as a `number[]`: a new array is built, each element cast to the element type as it is
    // assigned - nested arrays in turn. The new array is a copy, so later changes to one of them are not
    // seen through the other. An array literal met at a union or a `const` binding gets here with s32
    // elements (see castConstArrayToArray), and so does a variable holding one.
    static bool adaptableSignature(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                   mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults, bool &dropResult);
    static bool adaptableToRestArray(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                     mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults,
                                     mlir::Type restArray, bool &dropResult, size_t &fixedCount);
    static mlir::Type restArrayOf(mlir_ts::FunctionType funcType);
    static bool isDictionaryClass(mlir::Type type);

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castArrayElementwise(mlir::Location location, mlir_ts::ArrayType arrayType, mlir::Value value, mlir_ts::ArrayType srcArrayType, const GenContext &genContext)
    {
        auto isNumeric = [](mlir::Type type) {
            return isa<mlir::IntegerType>(type) || isa<mlir::FloatType>(type) || isa<mlir_ts::NumberType>(type);
        };

        std::function<bool(mlir::Type)> isNumericSource = [&](mlir::Type type) {
            // (`V[]` in `type V = number | V[]` is asked about itself without end)
            if (auto selfArray = dyn_cast<mlir_ts::ArrayType>(type); selfArray && isa<mlir_ts::RecursiveAliasType>(selfArray.getStoredElement()))
            {
                return false;
            }

            if (auto nestedArrayType = dyn_cast<mlir_ts::ArrayType>(type))
            {
                return isNumericSource(nestedArrayType.getElementType());
            }

            // number literals, and unions of them (`(0 | 1)[]` of a callback `(_, j) => i === j ? 1 : 0`, #1807)
            auto isNumericLiteral = [&](mlir::Type member) {
                auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
                return literalType && (isa<mlir::IntegerType>(literalType.getElementType())
                                       || isa<mlir::FloatType>(literalType.getElementType())
                                       || isa<mlir_ts::NumberType>(literalType.getElementType()));
            };
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                // ...and a union of arrays of them (`(number[] | s32[])[]`, #1941): each element cast from the member it is
                return llvm::all_of(unionType.getTypes(), isNumericLiteral)
                       || llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                              return isa<mlir_ts::ArrayType>(member) && isNumericSource(member)
                                     || isa<mlir_ts::ArrayType>(member)
                                            && isa<mlir_ts::NumberType>(mlir::cast<mlir_ts::ArrayType>(member).getElementType());
                          });
            }

            // (a list of lengths is of `index`)
            return isa<mlir::IntegerType, mlir::IndexType>(type) || isa<mlir::FloatType>(type) || isNumericLiteral(type);
        };

        // what a number can be assigned to: another number type, `any`, or a union holding a number
        std::function<bool(mlir::Type)> isNumericTarget = [&](mlir::Type type) {
            if (auto nestedArrayType = dyn_cast<mlir_ts::ArrayType>(type))
            {
                return isNumericTarget(nestedArrayType.getElementType());
            }

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                return llvm::any_of(unionType.getTypes(), isNumeric);
            }

            return isNumeric(type) || isa<mlir_ts::AnyType>(type) || isa<mlir_ts::UnknownType>(type);
        };

        auto srcElementType = srcArrayType.getElementType();
        auto elementType = arrayType.getElementType();

        // (the assertion is this cast's, not the casts that build the new array's elements)
        auto asserted = castIsAssertion;
        MLIRValueGuard<bool> assertionGuard(castIsAssertion);
        castIsAssertion = false;
        auto assertsElements = false;

        // ...and an array of any other elements given as `any[]` (`("a" | "b")[]` for a parameter
        // `ReadonlyArray<T>` inferred `any`): each element is boxed on its own
        auto boxesElements = [&]() {
            return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(elementType)
                && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(srcElementType);
        };

        // ...and an array of a union said to be an array of members of it (`x.slice(1) as readonly string[]` of
        // `[number, string] | [number, string, string]`, TSLANG 191): each element is read as the member it is said to be.
        // The array itself cannot be: its elements are unions, laid out as such ("cast from array type ... is not
        // supported" when it was lowered). Only asserted: TypeScript refuses `const s: string[] = m`
        auto narrowsElements = [&]() {
            if (!asserted)
            {
                return false;
            }

            // (objects of one shape said to be of several, `list as Shape[]` of `[{ kind: "circle", r: 2 }, { kind: "sq", s: 3 }]`:
            // each the one its tag names, castToShapeOfTag)
            mlir::Type srcBaseType;
            if (auto shapes = dyn_cast<mlir_ts::UnionType>(elementType);
                shapes && isa<mlir_ts::ObjectType>(srcElementType) && llvm::all_of(shapes.getTypes(), llvm::IsaPred<mlir_ts::ObjectType>))
            {
                return mth.isUnionTypeNeedsTag(location, shapes, srcBaseType);
            }

            // (a union with no tag - classes, `T | null` of a reference - is laid out as its members are: cast as it is,
            // the same array, as before)
            auto srcUnionType = dyn_cast<mlir_ts::UnionType>(srcElementType);
            if (!srcUnionType || !mth.isUnionTypeNeedsTag(location, srcUnionType, srcBaseType))
            {
                return false;
            }

            SmallVector<mlir::Type> members;
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(elementType))
            {
                members.append(unionType.getTypes().begin(), unionType.getTypes().end());
            }
            else
            {
                members.push_back(elementType);
            }

            return llvm::all_of(members, [&](mlir::Type member) {
                if (llvm::is_contained(srcUnionType.getTypes(), member))
                {
                    return true;
                }

                // (a list in it read as a list of some of its types, `rows as string[][]` of an `Expr[]`, #3055)
                return isa<mlir_ts::ArrayType>(member) && !isa<mlir_ts::UnionType>(elementType)
                    && llvm::any_of(srcUnionType.getTypes(), llvm::IsaPred<mlir_ts::ArrayType>);
            });
        };

        // ...and an array of functions given as an array of a signature a function of theirs is adapted to (`[() => k +
        // 1]` - an `(() => s32)[]`, the literal an integer - given as `(() => number)[]`): each element is cast as a
        // function is, its adapter widening the result (adaptableSignature)
        auto adaptsFunctions = [&]() {
            auto signatureOf = [](mlir::Type type, mlir::ArrayRef<mlir::Type> &inputs, mlir::TypeRange &results) {
                if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
                {
                    inputs = funcType.getInputs();
                    results = funcType.getResults();
                    return true;
                }

                if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(type))
                {
                    inputs = hybridFuncType.getInputs();
                    results = hybridFuncType.getResults();
                    return true;
                }

                // (a closure's own type has its captures first, which no caller gives: `[1, 2].map(n => () => n * 2)`
                // given as `(() => number)[]`, #2179)
                if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(type); boundFuncType && !boundFuncType.getInputs().empty())
                {
                    inputs = boundFuncType.getInputs().drop_front();
                    results = boundFuncType.getResults();
                    return true;
                }

                return false;
            };

            mlir::ArrayRef<mlir::Type> srcInputs, destInputs;
            mlir::TypeRange srcResults, destResults;
            auto dropResult = false;
            if (!signatureOf(srcElementType, srcInputs, srcResults) || !signatureOf(elementType, destInputs, destResults))
            {
                return false;
            }

            // (and functions of the same signature given as closures, `[(x: number) => x + 1]` as `F[]` of a `type F =
            // (x: number) => number`: each element made one, as a function given for a closure is)
            if (isa<mlir_ts::FunctionType, mlir_ts::BoundFunctionType>(srcElementType) && isa<mlir_ts::HybridFunctionType>(elementType)
                && srcInputs == destInputs && llvm::equal(srcResults, destResults))
            {
                return true;
            }

            return adaptableSignature(srcInputs, srcResults, destInputs, destResults, dropResult);
        };

        // ...and an array of tuples given as an array of an object type over them (object-literal references): each
        // element is made an object of its own
        auto boxesTuples = [&]() {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(elementType);
            return objectType && isa<mlir_ts::TupleType>(objectType.getStorageType())
                && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(srcElementType);
        };

        // ...and an array of objects given as an array of an interface they fit (`const lines = [{ unit: 12.5, qty: 2 }];
        // sum(lines)` of `sum(l: Line[])`, #1786): each element is given as the interface, over the same object, so a
        // field written through it is the object's. An interface value is not laid out as an object reference ("cast
        // from array type ... is not supported" when it was lowered)
        auto makesInterfaces = [&]() {
            if (!isa<mlir_ts::InterfaceType>(elementType))
            {
                return false;
            }

            // (and class objects, `ps: P[]` given as `Named[]`, #1983: each the interface over the object)
            auto fits = [](mlir::Type type) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
                return (objectType && isa<mlir_ts::TupleType>(objectType.getStorageType()))
                    || isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ClassType>(type);
            };
            // (and the interface's own values beside them, `[...jobs, { name: "z" }]`, or objects of several kinds, `[{ get },
            // { get, align }]`: #2999, #3009, #3017)
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(srcElementType))
            {
                mlir::Type baseType;
                return mth.isUnionTypeNeedsTag(location, unionType, baseType)
                    && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return member == elementType || fits(member); });
            }

            return fits(srcElementType);
        };

        // `Object.keys(x) as (keyof typeof x)[]`: a key is a string, whatever its type says, and the array is the same one
        // (#1638). Only asserted: TypeScript refuses a `string[]` for a `("a" | "b")[]`
        auto isText = [&](mlir::Type type) {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            return unionType ? llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return isa<mlir_ts::StringType>(mth.stripLiteralType(member)); })
                             : isa<mlir_ts::StringType>(mth.stripLiteralType(type));
        };
        // (and arrays of arrays of them, `("#" | ".")[][]` given as `string[][]`, and of objects with such a field, `{ k: "x" |
        // "y" }[]` as `{ k: string }[]`: the inner arrays and the objects are the same ones too)
        auto textMadeLiteral = false;
        std::function<bool(mlir::Type, mlir::Type)> sameButTexts = [&](mlir::Type srcType, mlir::Type destType) {
            if (srcType == destType)
            {
                return true;
            }

            if (isText(srcType) && isText(destType))
            {
                textMadeLiteral = textMadeLiteral || isa<mlir_ts::StringType>(srcType);
                return true;
            }

            auto srcArray = dyn_cast<mlir_ts::ArrayType>(srcType);
            auto destArray = dyn_cast<mlir_ts::ArrayType>(destType);
            if (srcArray && destArray)
            {
                return sameButTexts(srcArray.getElementType(), destArray.getElementType());
            }

            auto srcObject = dyn_cast<mlir_ts::ObjectType>(srcType);
            auto destObject = dyn_cast<mlir_ts::ObjectType>(destType);
            auto srcTuple = srcObject ? dyn_cast<mlir_ts::TupleType>(srcObject.getStorageType()) : mlir_ts::TupleType();
            auto destTuple = destObject ? dyn_cast<mlir_ts::TupleType>(destObject.getStorageType()) : mlir_ts::TupleType();
            return srcTuple && destTuple && srcTuple.getFields().size() == destTuple.getFields().size()
                && llvm::all_of(llvm::zip(srcTuple.getFields(), destTuple.getFields()), [&](auto fields) {
                       auto [srcField, destField] = fields;
                       return srcField.id == destField.id && sameButTexts(srcField.type, destField.type);
                   });
        };

        if (srcElementType != elementType && sameButTexts(srcElementType, elementType))
        {
            if (!asserted && textMadeLiteral)
            {
                emitError(location) << TSLANG_CODE(20363) << "type '" << to_print(srcArrayType) << "' is not assignable to type '" << to_print(arrayType) << "'";
                return ValueOrLogicalResult(mlir::failure());
            }

            return ValueOrLogicalResult(V(builder.create<mlir_ts::CastOp>(location, arrayType, value)));
        }

        // ...and an array of `any` given as an array of a type (`const ns: number[] = xs` of an `any[]`, #1840): each element
        // is read out of its box as that type, checked at run time
        auto unboxesElements = [&]() {
            // (and an `unknown[]` said to be one, #3002)
            return (isa<mlir_ts::AnyType>(srcElementType) || (asserted && isa<mlir_ts::UnknownType>(srcElementType)))
                && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(elementType);
        };

        // ...and an array of objects whose numbers are integers given as an array of objects of numbers (`lines: [{ qty: 2 }]`
        // in a literal whose other element has `lines: [] as { qty: number }[]`, #2054): each element is made the other
        // object, as a `{ qty: s32 }` given as a `{ qty: number }` is - field by field, the same names in the same order,
        // each the same type or a number widened (nested arrays and objects in turn)
        std::function<bool(mlir::Type, mlir::Type)> widensFields = [&](mlir::Type srcType, mlir::Type destType) {
            if (srcType == destType)
            {
                return true;
            }

            if (isNumericSource(srcType) && isNumericTarget(destType))
            {
                return true;
            }

            // (a field of a few texts beside it, `{ k: "x" | "y", n: s32 }` given as `{ k: string, n: number }`)
            if (isText(srcType) && isText(destType))
            {
                return asserted || !isa<mlir_ts::StringType>(srcType);
            }

            auto srcArray = dyn_cast<mlir_ts::ArrayType>(srcType);
            auto destArray = dyn_cast<mlir_ts::ArrayType>(destType);
            if (srcArray && destArray)
            {
                return widensFields(srcArray.getElementType(), destArray.getElementType());
            }

            auto srcObject = dyn_cast<mlir_ts::ObjectType>(srcType);
            auto destObject = dyn_cast<mlir_ts::ObjectType>(destType);
            auto srcTuple = srcObject ? dyn_cast<mlir_ts::TupleType>(srcObject.getStorageType()) : mlir_ts::TupleType();
            auto destTuple = destObject ? dyn_cast<mlir_ts::TupleType>(destObject.getStorageType()) : mlir_ts::TupleType();
            if (!srcTuple || !destTuple || srcTuple.getFields().size() != destTuple.getFields().size())
            {
                return false;
            }

            for (auto [srcField, destField] : llvm::zip(srcTuple.getFields(), destTuple.getFields()))
            {
                if (srcField.id != destField.id || !widensFields(srcField.type, destField.type))
                {
                    return false;
                }
            }

            return true;
        };
        auto widensObjects = [&]() {
            return isa<mlir_ts::ObjectType>(srcElementType) && isa<mlir_ts::ObjectType>(elementType)
                && widensFields(srcElementType, elementType);
        };

        // ...and an array of objects given as an array of an object type of fewer fields, or of others (`first(xs)` of `xs = [{ k: "a",
        // go: 1 }]` and `first(list: { k: string }[])`, #3113): each element as one object is, the same object where the type's
        // fields are its first ones. Not the same array: a smaller object put into it was read and released as a larger one
        auto viewsObjects = [&]() {
            auto fieldsOf = [&](mlir::Type type) {
                auto unionType = dyn_cast<mlir_ts::UnionType>(type);
                mlir::Type baseType;
                auto objectType = dyn_cast<mlir_ts::ObjectType>(
                    unionType && !mth.isUnionTypeNeedsTag(location, unionType, baseType) && baseType ? baseType : type);
                return objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
            };
            auto srcFields = fieldsOf(srcElementType);
            auto destFields = fieldsOf(elementType);
            return srcFields && destFields && srcFields != destFields;
        };

        // ...and an array of a type given as an array of a union it is a member of, or of what may be undefined (`const u:
        // (number | string)[] = names` of a `string[]`): each element is made the union's, which is laid out with its tag.
        // It was refused when lowered, "cast from array type ... is not supported"; an `s32[]` was taken
        auto joinsUnion = [&]() {
            std::function<void(mlir::Type, SmallVector<mlir::Type> &)> addMembers = [&](mlir::Type type, SmallVector<mlir::Type> &members) {
                if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                {
                    for (auto member : unionType.getTypes())
                    {
                        addMembers(member, members);
                    }
                }
                else if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
                {
                    addMembers(optionalType.getElementType(), members);
                    members.push_back(getUndefinedType());
                }
                else
                {
                    members.push_back(type);
                }
            };

            // (one with no tag - classes, `T | null` of a reference - is laid out as its members are: the same array)
            mlir::Type baseType;
            auto unionType = dyn_cast<mlir_ts::UnionType>(elementType);
            if (!isa<mlir_ts::OptionalType>(elementType) && !(unionType && mth.isUnionTypeNeedsTag(location, unionType, baseType)))
            {
                return false;
            }

            SmallVector<mlir::Type> srcMembers, members;
            addMembers(srcElementType, srcMembers);
            addMembers(elementType, members);
            // (or a number, a text or a boolean of a kind the union has: `[1, "b"]`, an `(s32 | string)[]`, and
            // `(1 | "b")[]` given as `(number | string)[]`)
            return llvm::all_of(srcMembers, [&](mlir::Type member) {
                return llvm::is_contained(members, member)
                    || (!isa<mlir_ts::ArrayType, mlir_ts::UnionType>(member) && isNumericSource(member) && llvm::any_of(members, isNumeric))
                    || (isa<mlir_ts::LiteralType>(member) && llvm::is_contained(members, mth.stripLiteralType(member)));
            });
        };

        if (srcElementType == elementType
            || !((isNumericSource(srcElementType) && isNumericTarget(elementType)) || boxesElements() || (assertsElements = narrowsElements())
                 || adaptsFunctions() || boxesTuples() || makesInterfaces() || unboxesElements() || widensObjects() || joinsUnion() || viewsObjects()))
        {
            return std::nullopt;
        }

        SymbolTableScopeT varScope(symbolTable);

        auto length = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), value);
        auto newArray = builder.create<mlir_ts::NewArrayOp>(location, arrayType, length);

        auto srcArrayVarDecl = std::make_shared<VariableDeclarationDOM>(".src_array", srcArrayType, location);
        DECLARE(srcArrayVarDecl, value);

        auto dstArrayVarDecl = std::make_shared<VariableDeclarationDOM>(".dst_array", arrayType, location);
        DECLARE(dstArrayVarDecl, newArray);

        NodeFactory nf(NodeFactoryFlags::None);

        auto _src_array_ident = nf.createIdentifier(S(".src_array"));
        auto _dst_array_ident = nf.createIdentifier(S(".dst_array"));
        auto _i = nf.createIdentifier(S(".i"));

        // for (.i = 0; .i < .src_array.length; ++.i) .dst_array[.i] = .src_array[.i];
        // `.i` is a local slot of the copy: a `let` of the loop was a module global in the top-level code, and a
        // second cast there defined it again ("redefinition of symbol named '.i'")
        auto s32Type = mlir::IntegerType::get(builder.getContext(), 32, mlir::IntegerType::Signed);
        auto zero = builder.create<mlir_ts::ConstantOp>(location, s32Type, builder.getIntegerAttr(s32Type, 0));
        auto counter = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(s32Type), zero,
                                                           builder.getBoolAttr(false), builder.getIndexAttr(0));
        auto counterVarDecl = std::make_shared<VariableDeclarationDOM>(".i", s32Type, location);
        counterVarDecl->setReadWriteAccess(true);
        DECLARE(counterVarDecl, counter);

        auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken),
                                              nf.createPropertyAccessExpression(_src_array_ident, nf.createIdentifier(S(LENGTH_FIELD_NAME))));

        auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);

        // (an array asserted to be one of some of its types: each element is asserted so, `.src_array[.i] as T`. Assigned, a null
        // or a list among the types was refused, `e as number[]` of a `(number | null | J[])[]`, #3055)
        GenContext elementGenContext(genContext);
        Expression element = nf.createElementAccessExpression(_src_array_ident, _i);
        if (assertsElements)
        {
            elementGenContext.typeAliasMap.insert_or_assign(".ELEMENT_T", elementType);
            element = nf.createAsExpression(element, nf.createTypeReferenceNode(nf.createIdentifier(S(".ELEMENT_T")).as<Node>()));
        }

        auto assign = nf.createExpressionStatement(
            nf.createBinaryExpression(nf.createElementAccessExpression(_dst_array_ident, _i), nf.createToken(SyntaxKind::EqualsToken), element));

        if (mlir::failed(mlirGen(nf.createForStatement(undefined, cond, incr, assign), elementGenContext)))
        {
            return mlir::failure();
        }

        return V(newArray);
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castTupleLikeVariants(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        // an array or a string given where only a length is wanted, `{ length: number }`: an object of its own with the
        // length copied, as a class's fields are (#2440); an interface reads it instead (castLengthToInterface)
        if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::StringType>(mth.stripLiteralType(valueType)))
        {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
            auto lengthType = dyn_cast_or_null<mlir_ts::TupleType>(objectType ? objectType.getStorageType() : type);
            if (lengthType && lengthType.size() == 1
                && lengthType.getFieldInfo(0).id == MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, builder.getContext())
                && mth.isNumericType(lengthType.getFieldInfo(0).type))
            {
                auto length = mlirGenPropertyAccessExpression(location, value, LENGTH_FIELD_NAME, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(length)
                CAST_A(fieldValue, location, lengthType.getFieldInfo(0).type, V(length), genContext);
                auto lengthObject = V(builder.create<mlir_ts::CreateTupleOp>(location, lengthType, mlir::ValueRange{fieldValue}));
                if (!objectType)
                {
                    return lengthObject;
                }

                return cast(location, type, lengthObject, genContext);
            }
        }

        // const tuple to tuple
        if (auto srcConstTupleType = dyn_cast<mlir_ts::ConstTupleType>(valueType))
        {
            if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ClassType>(type))
            {
                // the copy is a tuple of the type the casts below read the constant as
                auto copied = copyArraysOfConstTuple(location, value, srcConstTupleType, genContext);
                EXIT_IF_FAILED(copied)
                if (auto copiedValue = V(copied))
                {
                    if (copiedValue.getType() == type)
                    {
                        return copied;
                    }

                    value = copiedValue;
                }
            }

            ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                fields = tupleType.getFields();
                return castTupleToTuple(location, value, mth.convertConstTupleTypeToTupleType(srcConstTupleType), fields, genContext);
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                fields = constTupleType.getFields();
                return castTupleToTuple(location, value, mth.convertConstTupleTypeToTupleType(srcConstTupleType), fields, genContext);
            }
            else if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                fields = mlir::cast<mlir_ts::ClassStorageType>(classType.getStorageType()).getFields();
                return castTupleToClass(location, value, mth.convertConstTupleTypeToTupleType(srcConstTupleType), fields, classType, genContext);
            }
            else if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
            {
                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }
        }

        // tuple to tuple
        if (auto srcTupleType = dyn_cast<mlir_ts::TupleType>(valueType))
        {
            // (`["a", "b"] as const` given for a `readonly string[]`, the only array TypeScript gives it for: one of its elements)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
                arrayType && !srcTupleType.getFields().empty() && isTupleOfElements(srcTupleType)
                && llvm::all_of(srcTupleType.getFields(), [](auto &field) { return isa<mlir_ts::LiteralType>(field.type); }))
            {
                if (auto arrayValue = mlirGenTupleAsArray(location, value, genContext, arrayType.getElementType()))
                {
                    return arrayValue;
                }
            }

            ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                fields = tupleType.getFields();
                return castTupleToTuple(location, value, srcTupleType, fields, genContext);
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                fields = constTupleType.getFields();
                return castTupleToTuple(location, value, srcTupleType, fields, genContext);
            }
            else if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                // a record with a run-time field (`const p: P = { x: 1, items: [i, 2] }`) makes the
                // instance from its fields, as a constant record does (#487)
                fields = mlir::cast<mlir_ts::ClassStorageType>(classType.getStorageType()).getFields();
                return castTupleToClass(location, value, srcTupleType, fields, classType, genContext);
            }
            else if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
            {
                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }
        }

        // class to tuple
        if (auto classType = dyn_cast<mlir_ts::ClassType>(valueType))
        {
            ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
            // ...and to an object type over a tuple (object-literal references): its fields copied, as for a tuple, in
            // an object of their own (a bare cast read the class object's vtable as the first field)
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
            {
                if (auto storageTupleType = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
                {
                    fields = storageTupleType.getFields();
                    auto tupleValue = castClassToTuple(location, value, classType, fields, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(tupleValue)
                    return cast(location, type, V(tupleValue), genContext);
                }
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                fields = tupleType.getFields();
                return castClassToTuple(location, value, classType, fields, genContext);
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                fields = constTupleType.getFields();
                return castClassToTuple(location, value, classType, fields, genContext);
            }
        }

        // interface to tuple
        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(valueType))
        {
            ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
            // ...and to an object type over a tuple (object-literal references): its fields copied, as for a tuple, in
            // an object of their own (it was a bare cast, the interface's two words read as the object's one)
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
            {
                if (auto storageTupleType = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
                {
                    fields = storageTupleType.getFields();
                    auto tupleValue = castInterfaceToTuple(location, value, interfaceType, fields, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(tupleValue)
                    return cast(location, type, V(tupleValue), genContext);
                }
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                fields = tupleType.getFields();
                return castInterfaceToTuple(location, value, interfaceType, fields, genContext);
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                fields = constTupleType.getFields();
                return castInterfaceToTuple(location, value, interfaceType, fields, genContext);
            }
            else if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                return castInterfaceToClass(location, value, classType, genContext);
            }
        }

        // boxed object (see docs/object-literal-boxing-design.md) to tuple: unbox the pointer
        // (reverse of the NewOp+StoreOp+CastOp boxing recipe) then reuse tuple-to-tuple casting.
        // This is a copy -- the destination tuple/const-tuple no longer aliases the boxed object.
        if (auto srcObjectType = dyn_cast<mlir_ts::ObjectType>(valueType))
        {
            // (only a boxed tuple: `object` itself (`lookup<T extends object = object>()`) has no fields to read,
            // and its storage read as a tuple was garbage - a crash about every other run)
            auto boxedTupleType = dyn_cast_or_null<mlir_ts::TupleType>(
                mth.convertConstTupleTypeToTupleType(srcObjectType.getStorageType()));
            if ((isa<mlir_ts::TupleType>(type) || isa<mlir_ts::ConstTupleType>(type)) && !boxedTupleType)
            {
                emitError(location) << TSLANG_CODE(20365) << "can't cast '" << to_print(valueType) << "' to '" << to_print(type)
                                    << "': the object's fields are not known";
                return mlir::failure();
            }

            if (isa<mlir_ts::TupleType>(type) || isa<mlir_ts::ConstTupleType>(type))
            {
                // storage type is whatever was boxed (tuple/const-tuple); normalize to a
                // mutable TupleType, both for the load and for castTupleToTuple's src param.
                auto srcTupleType = boxedTupleType;

                // RefType (not ValueRefType -- PropertyRefOp's operand is restricted to
                // AnyStructRefLike, which ValueRefType is not part of); mapTupleToFields
                // recovers this ref straight back from the LoadOp below for by-field access.
                auto refType = mlir_ts::RefType::get(srcTupleType);
                auto valueAddr = builder.create<mlir_ts::CastOp>(location, refType, value);
                auto unboxedTuple = builder.create<mlir_ts::LoadOp>(location, srcTupleType, valueAddr);

                ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
                if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
                {
                    fields = tupleType.getFields();
                }
                else
                {
                    fields = mlir::cast<mlir_ts::ConstTupleType>(type).getFields();
                }

                return castTupleToTuple(location, unboxedTuple, srcTupleType, fields, genContext);
            }

            // an object literal is boxed for its methods and accessors, which a class instance cannot
            // have of its own: it takes them from its class's vtable. The cast was a reinterpretation
            // of the pointer, so the class read its fields and vtable out of the literal's layout -
            // garbage, and a crash on a method call (#494).
            if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                // ...but one with fields only (every literal is an object, object-literal references) is a record: the
                // instance is made from its fields, as from the tuple it was (castTupleToClass, #487)
                auto isFunctionField = [](const mlir_ts::FieldInfo &field) {
                    return isa<mlir_ts::FunctionType, mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(field.type);
                };
                if (boxedTupleType && llvm::none_of(boxedTupleType.getFields(), isFunctionField))
                {
                    auto valueAddr = builder.create<mlir_ts::CastOp>(location, mlir_ts::RefType::get(boxedTupleType), value);
                    auto unboxedTuple = builder.create<mlir_ts::LoadOp>(location, boxedTupleType, valueAddr);
                    return castTupleToClass(location, unboxedTuple, boxedTupleType, boxedTupleType.getFields(), classType,
                                            genContext);
                }

                emitError(location) << TSLANG_CODE(20366) << "an object literal with methods or accessors cannot be assigned to class '"
                    << to_print(classType)
                    << "': a class instance takes its methods from its class; use 'new', or an interface type";
                return mlir::failure();
            }
        }

        return std::nullopt;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToOptionalType(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            if (valueType == getUndefinedType())
            {
                return V(builder.create<mlir_ts::OptionalUndefOp>(location, optType));
            }
            else if (auto optValueType = dyn_cast<mlir_ts::OptionalType>(valueType))
            {
                auto condValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value);
                return optionalValueOrUndefined(
                    location,
                    condValue,
                    [&](auto genContext)
                    {
                        auto valueFromOptional = builder.create<mlir_ts::ValueOp>(location, optValueType.getElementType(), value);
                        return cast(location, optType.getElementType(), valueFromOptional, genContext);
                    },
                    genContext);
            }
            else if (isa<mlir_ts::AnyType>(valueType)
                     && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(optType.getElementType())
                     && !genContext.allowPartialResolve && compileOptions.memoryModel != MemoryModelOwn)
            {
                // an `any` holding undefined (`const s: string | undefined = a`, a field read through any that the
                // object has not got, #1818): the empty optional. It was cast to the element: a "string" of
                // "undefined", a number's 0. Of a union too (`string | number | null | undefined`, #1852): the union's string
                // member took the box's "undefined"
                TypeOfOpHelper toh(builder);
                auto typeOfValue = toh.typeOfLogic(location, value, valueType, compileOptions, /*asksNull*/ false);
                auto undefinedText = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(UNDEFINED_NAME));
                auto isThere = mlirGenBinaryValues(location, SyntaxKind::ExclamationEqualsEqualsToken, typeOfValue, undefinedText, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(isThere)
                CAST_A(condValue, location, getBooleanType(), V(isThere), genContext);
                // ...and one holding null (`const u: User | undefined = JSON.parse("null")`), which T has no place for: no value,
                // as `u == null` and `u?.name` say in JavaScript. It was cast to T: "Can't cast from any type", a text of
                // "null", a number's 0
                auto elementUnion = dyn_cast<mlir_ts::UnionType>(optType.getElementType());
                if (!isa<mlir_ts::NullType>(optType.getElementType())
                    && !(elementUnion && llvm::any_of(elementUnion.getTypes(), llvm::IsaPred<mlir_ts::NullType, mlir_ts::AnyType, mlir_ts::UnknownType>)))
                {
                    auto isNull = anyHoldsNull(location, value);
                    condValue = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                        builder.getI32IntegerAttr((int)SyntaxKind::AmpersandAmpersandToken), condValue,
                        builder.create<mlir_ts::ArithmeticUnaryOp>(location, getBooleanType(),
                            builder.getI32IntegerAttr((int)SyntaxKind::ExclamationToken), isNull));
                }

                return optionalValueOrUndefined(
                    location,
                    condValue,
                    [&](auto genContext) { return cast(location, optType.getElementType(), value, genContext); },
                    genContext);
            }
            else
            {
                CAST_A(valueCasted, location, optType.getElementType(), value, genContext);
                return V(builder.create<mlir_ts::OptionalValueOp>(location, optType, valueCasted));
            }
        }

        return std::nullopt;
    }

    // The first interface member of a union whose every required field and method an object literal, a
    // tuple or a class object has, by name; null for another value or when none fits.
    mlir::Type MLIRGenImpl::interfaceMemberFitting(mlir_ts::UnionType unionType, mlir::Type valueType)
    {
        if (!isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ClassType>(valueType))
        {
            return mlir::Type();
        }

        // a field or a method of that name, as `"k" in v` asks of one value (mlirGenInLogic)
        // (and not one that gives a text where the interface's gives a number, #2712)
        auto kindOf = [&](mlir::Type type) {
            type = mth.stripLiteralType(mth.stripOptionalType(type));
            return isa<mlir_ts::StringType, mlir_ts::CharType>(type) ? 1 : mth.isNumericType(type) ? 2 : isa<mlir_ts::BooleanType>(type) ? 3 : 0;
        };
        auto has = [&](mlir::Attribute id, mlir::Type memberType) {
            auto type = mth.getFieldTypeByFieldName(valueType, id);
            if (type && memberType && mth.isAnyFunctionType(type) && mth.isAnyFunctionType(memberType))
            {
                type = mth.getReturnTypeFromFuncRef(type);
                memberType = mth.getReturnTypeFromFuncRef(memberType);
                if (!type || !memberType)
                {
                    return true;
                }
            }

            return type && (!memberType || !kindOf(type) || !kindOf(memberType) || kindOf(type) == kindOf(memberType));
        };

        std::function<bool(InterfaceInfo::TypePtr)> fits = [&](InterfaceInfo::TypePtr interfaceInfo) {
            for (auto &extent : interfaceInfo->extends)
            {
                if (!fits(std::get<1>(extent)))
                {
                    return false;
                }
            }

            for (auto &method : interfaceInfo->methods)
            {
                if (!method.isConditional && !has(builder.getStringAttr(method.name), method.funcType))
                {
                    return false;
                }
            }

            for (auto &field : interfaceInfo->fields)
            {
                if (!field.isConditional && !has(field.id, field.type))
                {
                    return false;
                }
            }

            return true;
        };

        for (auto member : unionType.getTypes())
        {
            auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(member);
            auto interfaceInfo = interfaceType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : InterfaceInfo::TypePtr();
            if (interfaceInfo && fits(interfaceInfo))
            {
                return member;
            }
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::tupleMemberFitting(mlir::Location location, mlir_ts::UnionType unionType, mlir::Type valueType)
    {
        // an object type is an object over its fields' tuple (object-literal references): matched by those fields
        auto objectTuple = [](mlir::Type type) -> mlir::Type {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
            {
                return dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
            }

            return type;
        };

        valueType = objectTuple(valueType);
        llvm::ArrayRef<mlir_ts::FieldInfo> valueFields;
        if (auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(valueType))
        {
            valueFields = tupleType.getFields();
        }
        else if (auto constTupleType = dyn_cast_or_null<mlir_ts::ConstTupleType>(valueType))
        {
            valueFields = constTupleType.getFields();
        }
        else
        {
            return mlir::Type();
        }

        for (auto member : unionType.getTypes())
        {
            auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(objectTuple(member));
            if (!tupleType)
            {
                continue;
            }

            // a tuple of elements (`[1, "a"]` for `[number, string] | [number, string, string]`): the member of as
            // many elements, each of a type it can be given (TSLANG 191)
            auto positional = [](llvm::ArrayRef<mlir_ts::FieldInfo> fields) {
                return llvm::all_of(fields, [](const mlir_ts::FieldInfo &field) { return !field.id; });
            };
            if (positional(valueFields) && positional(tupleType.getFields()))
            {
                if (valueFields.size() == tupleType.getFields().size() &&
                    llvm::all_of(llvm::zip(valueFields, tupleType.getFields()), [&](auto pair) {
                        return mth.canCastFromTo(location, std::get<0>(pair).type, std::get<1>(pair).type);
                    }))
                {
                    return member;
                }

                continue;
            }

            // every field the value has is the member's, of a type it can be given; every other is optional
            // (a field that is an object type takes a literal's tuple: the cast makes the object)
            // (...and a choice of literals each of which is one, `{ b: n > 0 ? "p" : "z" }` for `{ b: string }`, #2848)
            auto literalsFit = [&](mlir::Type from, mlir::Type to) {
                auto fromUnion = dyn_cast<mlir_ts::UnionType>(from);
                auto toUnion = dyn_cast<mlir_ts::UnionType>(to);
                auto isOf = [&](mlir::Type member) {
                    auto base = mth.stripLiteralType(member);
                    return toUnion ? llvm::is_contained(toUnion.getTypes(), member) || llvm::is_contained(toUnion.getTypes(), base)
                                   : base == to || (mth.isNumericType(base) && mth.isNumericType(to));
                };
                return fromUnion && llvm::all_of(fromUnion.getTypes(), isOf);
            };
            auto fieldFits = [&](mlir::Type from, mlir::Type to) {
                return mth.canCastFromTo(location, from, to) || literalsFit(from, to)
                    || (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(from) && mth.canCastFromTo(location, from, objectTypesAsTuples(to)));
            };
            auto fits = llvm::all_of(valueFields, [&](const mlir_ts::FieldInfo &field) {
                auto index = tupleType.getIndex(field.id);
                return index >= 0 && fieldFits(field.type, tupleType.getFields()[index].type);
            });
            // (`msg?: undefined` is a field of the type `undefined`: optional as well, absentFieldValue)
            fits = fits && llvm::all_of(tupleType.getFields(), [&](const mlir_ts::FieldInfo &field) {
                return isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(field.type)
                    || llvm::any_of(valueFields, [&](const mlir_ts::FieldInfo &valueField) { return valueField.id == field.id; });
            });
            if (fits)
            {
                return member;
            }
        }

        return mlir::Type();
    }

    // A shape with an optional field (`{ foo?: number }`) given to a union with a member that has the field's type there
    // (`{ foo: number }`) and one that has `undefined` there (`{ foo?: undefined }`): the field tells which, at run time.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castOptionalFieldToUnionMember(mlir::Location location, mlir_ts::UnionType unionType,
                                                                                    mlir::Value value, const GenContext &genContext)
    {
        // (an object, and members of object types, by their tuples: object-literal references)
        auto srcTuple = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(mth.removeConstType(value.getType())));
        if (!srcTuple)
        {
            return std::nullopt;
        }

        auto srcFields = srcTuple.getFields();
        for (auto [indexValue, srcField] : llvm::enumerate(srcFields))
        {
            auto index = indexValue;
            auto optType = dyn_cast<mlir_ts::OptionalType>(srcField.type);
            if (!optType)
            {
                continue;
            }

            auto findMember = [&](std::function<bool(mlir::Type)> fieldFits) -> mlir::Type {
                for (auto subType : unionType.getTypes())
                {
                    auto memberTuple = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(subType));
                    if (!memberTuple || memberTuple.size() != srcTuple.size())
                    {
                        continue;
                    }

                    auto fits = true;
                    for (auto [memberIndex, memberField] : llvm::enumerate(memberTuple.getFields()))
                    {
                        auto &otherField = srcFields[memberIndex];
                        auto memberFieldType = mth.stripOptionalType(memberField.type);
                        fits = memberField.id == otherField.id
                               && (memberIndex == index ? fieldFits(memberFieldType)
                                                        : memberField.type == otherField.type
                                                              || mth.canCastFromTo(location, otherField.type, memberField.type));
                        if (!fits)
                        {
                            break;
                        }
                    }

                    if (fits)
                    {
                        return subType;
                    }
                }

                return mlir::Type();
            };

            auto elementType = optType.getElementType();
            auto withValue = findMember([&](mlir::Type fieldType) {
                return !isa<mlir_ts::UndefinedType>(fieldType)
                       && (fieldType == elementType || mth.canCastFromTo(location, elementType, fieldType));
            });
            auto withUndefined = findMember([](mlir::Type fieldType) { return isa<mlir_ts::UndefinedType>(fieldType); });
            if (!withValue || !withUndefined)
            {
                continue;
            }

            auto tupleValue = value;
            if (tupleValue.getType() != srcTuple)
            {
                auto result = cast(location, srcTuple, tupleValue, genContext);
                if (result.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                tupleValue = V(result);
            }

            auto readField = [&](size_t fieldIndex) -> mlir::Value {
                return builder.create<mlir_ts::ExtractPropertyOp>(location, srcTuple.getType(fieldIndex), tupleValue,
                                                                  builder.getDenseI64ArrayAttr({(int64_t)fieldIndex}));
            };

            auto makeMember = [&](mlir::Type memberType, bool hasValue) -> ValueOrLogicalResult {
                auto member = mlir::cast<mlir_ts::TupleType>(objectTypesAsTuples(memberType));
                SmallVector<mlir::Value> values;
                for (auto [memberIndex, memberField] : llvm::enumerate(member.getFields()))
                {
                    mlir::Value fieldValue;
                    if (memberIndex == index)
                    {
                        fieldValue = hasValue ? builder.create<mlir_ts::ValueOp>(location, elementType, readField(index)).getResult()
                                              : builder.create<mlir_ts::UndefOp>(location, getUndefinedType()).getResult();
                    }
                    else
                    {
                        fieldValue = readField(memberIndex);
                    }

                    if (fieldValue.getType() != memberField.type)
                    {
                        auto result = cast(location, memberField.type, fieldValue, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(result)
                        fieldValue = V(result);
                    }

                    values.push_back(fieldValue);
                }

                auto created = builder.create<mlir_ts::CreateTupleOp>(location, member, values);
                if (memberType != member)
                {
                    // (a member of an object type: the tuple made an object of it)
                    CAST_A(memberValue, location, memberType, created, genContext);
                    return cast(location, unionType, memberValue, genContext);
                }

                return V(builder.create<mlir_ts::CastOp>(location, unionType, created));
            };

            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), readField(index));
            MLIRCodeLogicHelper mclh(builder, location, compileOptions);
            return mclh.conditionalValue(
                hasValue, [&]() { return makeMember(withValue, true); },
                [&](mlir::Type) { return makeMember(withUndefined, false); });
        }

        return std::nullopt;
    }

    static bool adaptableSignature(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                   mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults, bool &dropResult);

    static bool isVoidResults(mlir::TypeRange results);

    // A member of a union of shapes whose methods the object's functions can be given as, through adapters (`{ run: () => 7 }`
    // for `{ run: () => string } | { run: () => number }`, a function returning an s32: no member's, "can't be stored", #2686)
    mlir::Type MLIRGenImpl::shapeWithAdaptableFunctions(mlir::Location location, mlir::ArrayRef<mlir::Type> members, mlir::Type valueType)
    {
        auto fieldsOf = [](mlir::Type shape) -> mlir::ArrayRef<mlir_ts::FieldInfo> {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(shape))
            {
                shape = objectType.getStorageType();
            }

            if (auto constTupleType = dyn_cast_or_null<mlir_ts::ConstTupleType>(shape))
            {
                return constTupleType.getFields();
            }

            auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(shape);
            return tupleType ? tupleType.getFields() : mlir::ArrayRef<mlir_ts::FieldInfo>();
        };

        // (the parameters a caller gives)
        auto inputsOf = [&](mlir::Type type) {
            mlir::ArrayRef<mlir::Type> inputs = mth.GetFunctionType(type).getInputs();
            auto objectType = inputs.empty() ? mlir_ts::ObjectType() : dyn_cast<mlir_ts::ObjectType>(inputs.front());
            auto takesThis = isa<mlir_ts::BoundFunctionType>(type)
                             || (objectType && isa<mlir_ts::ObjectStorageType>(objectType.getStorageType()));
            return takesThis && !inputs.empty() ? inputs.drop_front() : inputs;
        };

        auto valueFields = fieldsOf(valueType);
        auto isFunction = [&](mlir::Type type) {
            return !isa<mlir_ts::OptionalType>(type) && mth.isAnyFunctionType(type) && !mth.isGenericType(type) && mth.GetFunctionType(type)
                   && !mth.GetFunctionType(type).isVarArg();
        };
        if (!llvm::any_of(valueFields, [&](auto &field) { return isFunction(field.type); }))
        {
            return mlir::Type();
        }

        for (auto member : members)
        {
            auto memberFields = fieldsOf(member);
            auto fieldFits = [&](const mlir_ts::FieldInfo &field) {
                auto found = llvm::find_if(memberFields, [&](auto &memberField) { return field.id && memberField.id == field.id; });
                if (found == memberFields.end())
                {
                    return false;
                }

                if (!isFunction(field.type) || !isFunction(found->type))
                {
                    return mth.canCastFromTo(location, field.type, found->type);
                }

                auto dropResult = false;
                auto results = mth.GetFunctionType(field.type).getResults();
                auto memberResults = mth.GetFunctionType(found->type).getResults();
                return (inputsOf(field.type) == inputsOf(found->type)
                           && (results == memberResults || (isVoidResults(results) && isVoidResults(memberResults))))
                       || adaptableSignature(inputsOf(field.type), results, inputsOf(found->type), memberResults, dropResult);
            };
            if (!memberFields.empty() && llvm::all_of(valueFields, fieldFits)
                && llvm::all_of(memberFields, [&](auto &memberField) {
                       return isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(memberField.type)
                              || llvm::any_of(valueFields, [&](auto &field) { return field.id == memberField.id; });
                   }))
            {
                return member;
            }
        }

        return mlir::Type();
    }

    // A union's value is one of its members. An object that has fields of several object types of a union, where none of those
    // has them all, can't be given to it: what it is made, `chosen`, would be without the others. In TypeScript it is every
    // member it fits. Said of a literal for each field some member has, and of another object for those of the members it is.
    mlir::LogicalResult MLIRGenImpl::checkFieldsOfOneMember(mlir::Location location, mlir_ts::UnionType unionType, mlir::Type valueType,
                                                            mlir::Type chosen, bool isLiteral)
    {
        using Fields = llvm::SmallVector<mlir_ts::FieldInfo>;
        auto fieldsOf = [&](mlir::Type shape, Fields &fields) {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(shape))
            {
                shape = objectType.getStorageType();
            }

            return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(shape) && mlir::succeeded(mth.getFields(shape, fields, true))
                   && llvm::all_of(fields, [](auto &field) { return !!field.id; });
        };
        auto fieldOf = [](const Fields &fields, mlir::Attribute id) {
            auto found = llvm::find_if(fields, [&](auto &field) { return field.id == id; });
            return found == fields.end() ? nullptr : &*found;
        };
        auto isGiven = [&](mlir::Type given, mlir::Type memberType) {
            memberType = mth.stripOptionalType(memberType);
            if (isa<mlir_ts::LiteralType>(memberType))
            {
                return given == memberType;
            }

            given = mth.stripLiteralType(mth.stripOptionalType(given));
            return given == memberType || (mth.isNumericType(given) && mth.isNumericType(memberType));
        };

        Fields valueFields;
        Fields chosenFields;
        if (!fieldsOf(valueType, valueFields) || valueFields.empty() || !fieldsOf(chosen, chosenFields))
        {
            return mlir::success();
        }

        llvm::SmallVector<Fields> members;
        llvm::SmallVector<mlir::Attribute> known;
        for (auto member : unionType.getTypes())
        {
            Fields fields;
            if (!fieldsOf(member, fields))
            {
                continue;
            }

            auto isMember = llvm::all_of(fields, [&](auto &field) {
                auto *given = fieldOf(valueFields, field.id);
                return given ? isGiven(given->type, field.type) : isa<mlir_ts::OptionalType>(field.type);
            });
            // (`{ kind: "x", x: 1, y: 1 }` is no `{ kind: "y"; y: number }`: its tag says so, and `y` is an unknown field)
            auto isOfOtherTag = llvm::any_of(fields, [&](auto &field) {
                auto *given = fieldOf(valueFields, field.id);
                return given && isa<mlir_ts::LiteralType>(field.type) && isa<mlir_ts::LiteralType>(given->type) && given->type != field.type;
            });
            if (isLiteral ? !isOfOtherTag : isMember)
            {
                for (auto &field : fields)
                {
                    if (fieldOf(valueFields, field.id) && !llvm::is_contained(known, field.id))
                    {
                        known.push_back(field.id);
                    }
                }
            }

            members.push_back(std::move(fields));
        }

        if (llvm::any_of(members, [&](auto &fields) { return llvm::all_of(known, [&](auto id) { return !!fieldOf(fields, id); }); }))
        {
            return mlir::success();
        }

        for (auto id : known)
        {
            if (!fieldOf(chosenFields, id))
            {
                auto nameAttr = dyn_cast<mlir::StringAttr>(id);
                auto diag = emitError(location) << TSLANG_CODE(20907) << "an object with the fields of more than one type of '" << to_print(unionType)
                                                << "' can't be given to it: it is kept as one of them, '" << to_print(chosen) << "', which has no '";
                if (nameAttr)
                {
                    diag << nameAttr.getValue();
                }
                else
                {
                    diag << id;
                }

                diag << "'. Add a type with all of its fields to the union";
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    // `x as Shape` of an `x` out of `[{ kind: "circle", r: 2 }, { kind: "sq", s: 3 }]`, a `{ kind: string; r?: number; s?: number }`,
    // and a `type Shape = { kind: "circle"; r: number } | { kind: "sq"; s: number }`: the member its `kind` names, asked at run time
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToShapeOfTag(mlir::Location location, mlir_ts::UnionType unionType, mlir::Value value,
                                                                      const GenContext &genContext)
    {
        auto fieldsOf = [](mlir::Type type) {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
            auto tupleType = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
            return tupleType ? tupleType.getFields() : ArrayRef<mlir_ts::FieldInfo>();
        };
        auto fieldOf = [](ArrayRef<mlir_ts::FieldInfo> fields, mlir::Attribute id) {
            auto found = llvm::find_if(fields, [&](auto &field) { return field.id == id; });
            return found == fields.end() ? nullptr : &*found;
        };
        auto tagOf = [](const mlir_ts::FieldInfo *field) {
            auto literalType = field ? dyn_cast<mlir_ts::LiteralType>(field->type) : mlir_ts::LiteralType();
            return literalType ? dyn_cast<mlir::StringAttr>(literalType.getValue()) : mlir::StringAttr();
        };

        auto members = unionType.getTypes();
        auto valueFields = fieldsOf(value.getType());
        if (valueFields.empty() || llvm::none_of(valueFields, [&](auto &field) { return isDeclaredOptionalField(field.id, field.type); }))
        {
            return std::nullopt;
        }

        // the field of a text in the object, and of another one in each member
        auto isTag = [&](const mlir_ts::FieldInfo &field) {
            llvm::SmallDenseSet<mlir::Attribute> tags;
            return isa_and_nonnull<mlir::StringAttr>(field.id) && isa<mlir_ts::StringType>(field.type)
                && llvm::all_of(members, [&](mlir::Type member) {
                       auto tag = tagOf(fieldOf(fieldsOf(member), field.id));
                       return tag && tags.insert(tag).second;
                   });
        };
        auto tag = llvm::find_if(valueFields, isTag);
        auto canBeMade = [&](mlir::Type member) {
            return llvm::all_of(fieldsOf(member), [&](const mlir_ts::FieldInfo &field) {
                auto *given = fieldOf(valueFields, field.id);
                return isa_and_nonnull<mlir::StringAttr>(field.id)
                    && (given ? given == &*tag || mth.canCastFromTo(location, mth.stripOptionalType(given->type), mth.stripOptionalType(field.type))
                              : isa<mlir_ts::OptionalType>(field.type));
            });
        };
        if (tag == valueFields.end() || !llvm::all_of(members, canBeMade))
        {
            return std::nullopt;
        }

        SymbolTableScopeT varScope(symbolTable);
        auto objectDecl = std::make_shared<VariableDeclarationDOM>(".shaped", value.getType(), location);
        DECLARE(objectDecl, value);

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext shapeGenContext(genContext);
        shapeGenContext.clearReceiverTypes();
        shapeGenContext.typeAliasMap.insert_or_assign(".SHAPES_T", unionType);
        auto fieldRead = [&](mlir::Attribute id) {
            return nf.createPropertyAccessExpression(nf.createIdentifier(S(".shaped")),
                                                     nf.createIdentifier(stows(mlir::cast<mlir::StringAttr>(id).getValue().str())));
        };
        auto typeNamed = [&](std::string name) { return nf.createTypeReferenceNode(nf.createIdentifier(stows(name)).as<Node>()); };

        Expression chosen;
        for (auto index = (int)members.size() - 1; index >= 0; index--)
        {
            auto memberName = ".SHAPE_" + std::to_string(index) + "_T";
            shapeGenContext.typeAliasMap.insert_or_assign(memberName, members[index]);
            auto memberFields = fieldsOf(members[index]);
            auto text = stows(tagOf(fieldOf(memberFields, tag->id)).getValue().str());
            NodeArray<ObjectLiteralElementLike> properties;
            for (auto &field : memberFields)
            {
                auto *given = fieldOf(valueFields, field.id);
                if (!given)
                {
                    continue;
                }

                Expression read = given == &*tag ? nf.createStringLiteral(text).as<Expression>() : fieldRead(field.id).as<Expression>();
                if (isa<mlir_ts::OptionalType>(given->type) && !isa<mlir_ts::OptionalType>(field.type))
                {
                    read = nf.createNonNullExpression(read);
                }

                properties.push_back(nf.createPropertyAssignment(
                    nf.createIdentifier(stows(mlir::cast<mlir::StringAttr>(field.id).getValue().str())), read));
            }

            Expression made = nf.createAsExpression(nf.createAsExpression(nf.createObjectLiteralExpression(properties, false), typeNamed(memberName)),
                                                    typeNamed(".SHAPES_T"));
            chosen = !chosen ? made
                             : nf.createConditionalExpression(
                                   nf.createBinaryExpression(fieldRead(tag->id), nf.createToken(SyntaxKind::EqualsEqualsEqualsToken), nf.createStringLiteral(text)),
                                   nf.createToken(SyntaxKind::QuestionToken), made, nf.createToken(SyntaxKind::ColonToken), chosen).as<Expression>();
        }

        auto result = mlirGen(chosen, shapeGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        return V(result);
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToTaggedUnionType(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type baseType;
            if (mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                // some of a union's members, asserted (`x as T` of a `T | Date`, T a union): the rest are none of them
                if (valueIsAsserted)
                {
                    if (auto members = castUnionToItsMembers(location, type, value, genContext))
                    {
                        return *members;
                    }

                    if (auto shape = castToShapeOfTag(location, unionType, value, genContext))
                    {
                        return *shape;
                    }
                }

                auto types = unionType.getTypes();
                if (std::find(types.begin(), types.end(), valueType) == types.end())
                {
                    // a subclass object given to a union of its bases (`new Big()` for `Sq | Ci`, Big extends
                    // Ci): the nearest base the union has, its instanceof asking the object's own class (TSLANG 165)
                    if (auto valueClassType = dyn_cast<mlir_ts::ClassType>(valueType))
                    {
                        if (auto classInfo = getClassInfoByFullName(valueClassType.getName().getValue()))
                        {
                            llvm::SmallVector<ClassInfo::TypePtr> level{classInfo};
                            while (!level.empty())
                            {
                                llvm::SmallVector<ClassInfo::TypePtr> next;
                                for (auto &info : level)
                                {
                                    for (auto &base : info->baseClasses)
                                    {
                                        if (std::find(types.begin(), types.end(), base->classType) != types.end())
                                        {
                                            CAST(value, location, base->classType, value, genContext);
                                            return V(builder.create<mlir_ts::CastOp>(location, type, value));
                                        }

                                        next.push_back(base);
                                    }
                                }

                                level = std::move(next);
                            }

                            // ...or the interface its class says it implements, or one that one extends (`new Q()` for `A | B`, Q
                            // implements B: taken for an A, the first, #2712); else one it has every member of
                            std::function<bool(InterfaceInfo::TypePtr, mlir::Type)> isInterface = [&](InterfaceInfo::TypePtr info, mlir::Type member) {
                                return info->interfaceType == member
                                    || llvm::any_of(info->extends, [&](auto &extent) { return isInterface(std::get<1>(extent), member); });
                            };
                            std::function<bool(ClassInfo::TypePtr, mlir::Type)> implements = [&](ClassInfo::TypePtr info, mlir::Type member) {
                                return llvm::any_of(info->implements, [&](auto &implement) { return isInterface(implement.interface, member); })
                                    || llvm::any_of(info->baseClasses, [&](auto &base) { return implements(base, member); });
                            };
                            auto declared = llvm::find_if(types, [&](mlir::Type member) {
                                return isa<mlir_ts::InterfaceType>(member) && implements(classInfo, member);
                            });
                            if (auto memberType = declared != types.end() ? *declared : interfaceMemberFitting(unionType, valueType))
                            {
                                CAST(value, location, memberType, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    // a constant array literal given to a union of one-element tuple types, each an array of its literal
                    // (`["dup"]` for `["add"] | ["dup"]`): the member whose literals are its values - every member is cast
                    // to from a string array, so the first one was taken, or none ("can't be stored", #2050)
                    if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(valueType))
                    {
                        auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
                        auto values = constantOp ? dyn_cast_or_null<mlir::ArrayAttr>(constantOp.getValue()) : mlir::ArrayAttr();
                        if (values && values.size() > 0)
                        {
                            auto valueFits = [&](mlir::Attribute attr, mlir::Type elementType) {
                                auto literalFits = [&](mlir::Type member) {
                                    auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
                                    return literalType && literalType.getValue() == attr;
                                };
                                if (auto elementUnion = dyn_cast<mlir_ts::UnionType>(elementType))
                                {
                                    return llvm::any_of(elementUnion.getTypes(), literalFits);
                                }

                                return literalFits(elementType);
                            };

                            for (auto subType : types)
                            {
                                auto arrayType = dyn_cast<mlir_ts::ArrayType>(subType);
                                if (arrayType && llvm::all_of(values, [&](mlir::Attribute attr) { return valueFits(attr, arrayType.getElementType()); }))
                                {
                                    CAST(value, location, subType, value, genContext);
                                    return V(builder.create<mlir_ts::CastOp>(location, type, value));
                                }
                            }
                        }
                    }

                    // a union that may be null, given to one that takes null (`c ? null : 1`, a `1 | null`, for a `number |
                    // null`): what it holds, told by its tag, is cast - all of it was cast to the target's other
                    // member, and a null is no number ("Can't cast from union type", #2092)
                    if (auto valueUnion = dyn_cast<mlir_ts::UnionType>(valueType);
                        valueUnion && llvm::any_of(valueUnion.getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); })
                        && llvm::any_of(types, [](mlir::Type member) { return isa<mlir_ts::NullType>(member); })
                        && isUnionToldApartByTag(location, valueUnion, true))
                    {
                        return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) {
                            return cast(location, type, memberValue, genContext);
                        }, genContext);
                    }

                    // the members in the order they are tried for an object: the one with the most of its fields first
                    // (`{ t: string, v: number }` pushed to a `({ t: "(" } | { t: "num"; v: number })[]` was cast to the
                    // first, which it extends too, and its `v` was dropped, #2157)
                    auto tried = llvm::to_vector(types);
                    llvm::SmallVector<mlir_ts::FieldInfo> valueFields;
                    auto shapeFields = [&](mlir::Type shape, llvm::SmallVector<mlir_ts::FieldInfo> &fields) {
                        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(shape))
                        {
                            shape = objectType.getStorageType();
                        }

                        return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(shape) && mlir::succeeded(mth.getFields(shape, fields, true));
                    };
                    if (shapeFields(valueType, valueFields))
                    {
                        auto sharedFields = [&](mlir::Type member) {
                            llvm::SmallVector<mlir_ts::FieldInfo> memberFields;
                            if (!shapeFields(member, memberFields))
                            {
                                return -1;
                            }

                            // (a field counts for more than its type: `v: 1` is `v: number` before it is `v: string`)
                            auto shared = 0;
                            for (auto &memberField : memberFields)
                            {
                                for (auto &valueField : valueFields)
                                {
                                    if (memberField.id && valueField.id == memberField.id)
                                    {
                                        auto memberFieldType = mth.stripLiteralType(memberField.type);
                                        auto valueFieldType = mth.stripLiteralType(valueField.type);
                                        shared += 1000 + (memberFieldType == valueFieldType
                                                          || (mth.isNumericType(memberFieldType) && mth.isNumericType(valueFieldType)) ? 1 : 0);
                                    }
                                }
                            }

                            return shared;
                        };
                        llvm::stable_sort(tried, [&](mlir::Type left, mlir::Type right) { return sharedFields(left) > sharedFields(right); });

                        // ...and one that has every field of an object, of the types it has them, is the member, where the
                        // object has all it requires: a `v` of an s32 made it no member's to the test below but the smaller's
                        auto isWhole = [&](mlir::Type member) {
                            llvm::SmallVector<mlir_ts::FieldInfo> memberFields;
                            if (!shapeFields(member, memberFields))
                            {
                                return false;
                            }

                            auto fieldOf = [](ArrayRef<mlir_ts::FieldInfo> fields, mlir::Attribute id) {
                                return llvm::find_if(fields, [&](auto &field) { return field.id && field.id == id; });
                            };
                            return llvm::all_of(valueFields, [&](auto &valueField) {
                                       auto found = fieldOf(memberFields, valueField.id);
                                       if (found == ArrayRef<mlir_ts::FieldInfo>(memberFields).end())
                                       {
                                           return false;
                                       }

                                       auto memberFieldType = mth.stripLiteralType(found->type);
                                       auto valueFieldType = mth.stripLiteralType(valueField.type);
                                       return memberFieldType == valueFieldType
                                              || (isa<mlir_ts::NumberType>(memberFieldType) && isa<mlir::IntegerType>(valueFieldType));
                                   })
                                   && llvm::all_of(memberFields, [&](auto &memberField) {
                                          return fieldOf(valueFields, memberField.id) != ArrayRef<mlir_ts::FieldInfo>(valueFields).end();
                                      });
                        };
                        // ...and one that is several members, of which none has all of them (`o = { x: 1, y: 2 }` for `{ x: number } | { y:
                        // number }`), is made one of them: the fields of the other were gone, and `"y" in v` was false (#2925)
                        if (isa<mlir_ts::ObjectType>(valueType))
                        {
                            EXIT_IF_FAILED(checkFieldsOfOneMember(location, unionType, valueType, tried.front(), false))
                        }

                        if (isa<mlir_ts::ObjectType>(valueType) && sharedFields(tried.back()) < sharedFields(tried.front()) && isWhole(tried.front()))
                        {
                            CAST(value, location, tried.front(), value, genContext);
                            return V(builder.create<mlir_ts::CastOp>(location, type, value));
                        }
                    }

                    // a boolean, a number or a string given to a union that has only literals of it (`["btn", on && "on"]` of an
                    // `on: boolean`, elements of a `false | string`): one of those, as the type says
                    if (isa<mlir_ts::BooleanType, mlir_ts::NumberType, mlir_ts::StringType, mlir::IntegerType, mlir::FloatType>(valueType))
                    {
                        auto literal = llvm::find_if(types, [&](mlir::Type member) {
                            auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
                            return literalType && literalType.getElementType() == valueType;
                        });
                        if (literal != types.end())
                        {
                            auto literalValue = builder.create<mlir_ts::CastOp>(location, *literal, value);
                            return V(builder.create<mlir_ts::CastOp>(location, type, literalValue));
                        }
                    }

                    // find which type we can cast to (an object type as its tuple, when the value is a tuple: the cast to
                    // the member makes the object)
                    for (auto subType : tried)
                    {
                        auto asTuple = isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(valueType) ? objectTypesAsTuples(subType) : subType;
                        if (mth.canCastFromTo(location, valueType, asTuple))
                        {
                            CAST(value, location, subType, value, genContext);
                            return V(builder.create<mlir_ts::CastOp>(location, type, value));
                        }
                    }

                    // a function given to a union with one it can be given as, through an adapter (`() => 3` for `string | (() =>
                    // string) | (() => number)`, whose functions are one, `() => string | number`)
                    if (isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(valueType) && !mth.isGenericType(valueType))
                    {
                        // (`(...a: V[]) => 1` for a `(...args: V[]) => any`: the same parameters, the array is passed on)
                        auto isRest = mth.GetFunctionType(valueType).isVarArg();
                        auto inputsOf = [&](mlir::Type type) {
                            mlir::ArrayRef<mlir::Type> inputs = mth.GetFunctionType(type).getInputs();
                            return isa<mlir_ts::BoundFunctionType>(type) && !inputs.empty() ? inputs.drop_front() : inputs;
                        };
                        for (auto member : types)
                        {
                            auto dropResult = false;
                            // (`(a, b) => ...` for a `(...args: V[]) => V`: each parameter is an element of the array, #3035)
                            if (auto restArray = !isRest && isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType>(member)
                                    ? restArrayOf(mth.GetFunctionType(member)) : mlir::Type())
                            {
                                size_t fixedCount;
                                if (adaptableToRestArray(inputsOf(valueType), mth.GetFunctionType(valueType).getResults(), inputsOf(member),
                                                         mth.GetFunctionType(member).getResults(), restArray, dropResult, fixedCount))
                                {
                                    CAST(value, location, member, value, genContext);
                                    return V(builder.create<mlir_ts::CastOp>(location, type, value));
                                }

                                continue;
                            }

                            if (isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType>(member) && mth.GetFunctionType(member).isVarArg() == isRest
                                && (!isRest || inputsOf(valueType) == inputsOf(member))
                                && (adaptableSignature(inputsOf(valueType), mth.GetFunctionType(valueType).getResults(), inputsOf(member),
                                                       mth.GetFunctionType(member).getResults(), dropResult)
                                    // (a closure of the member's own type, which has what it captured before its parameters: nothing
                                    // to adapt, `const f: number | ((a: number) => number) = add(0.5)`, #3053; two results that are
                                    // not known, `{ [k: string]: Missing }`, are not the same one)
                                    || (isa<mlir_ts::BoundFunctionType>(valueType) && inputsOf(valueType) == inputsOf(member)
                                        && llvm::all_of(inputsOf(member), [](mlir::Type input) { return !!input; })
                                        && llvm::all_of(mth.GetFunctionType(member).getResults(), [](mlir::Type result) { return !!result; })
                                        && mth.GetFunctionType(valueType).getResults() == mth.GetFunctionType(member).getResults())))
                            {
                                CAST(value, location, member, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    if (auto member = shapeWithAdaptableFunctions(location, tried, valueType))
                    {
                        CAST(value, location, member, value, genContext);
                        return V(builder.create<mlir_ts::CastOp>(location, type, value));
                    }

                    // an object (a literal with a method, boxed) given to a union of object types: the member it
                    // extends, field by field (object-literal references)
                    if (auto valueObjectType = dyn_cast<mlir_ts::ObjectType>(valueType);
                        valueObjectType && isa<mlir_ts::TupleType>(valueObjectType.getStorageType()))
                    {
                        for (auto subType : tried)
                        {
                            auto memberObjectType = dyn_cast<mlir_ts::ObjectType>(subType);
                            if (!memberObjectType || !isa<mlir_ts::TupleType>(memberObjectType.getStorageType()))
                            {
                                continue;
                            }

                            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                            if (mth.extendsType(location, valueType, subType, typeParamsWithArgs) == ExtendsResult::True)
                            {
                                CAST(value, location, subType, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    // an object literal given to a union of shapes, without an optional field of the one it is
                    // (`{ label: o }` for `{ label: string; alias: string } | { label: object; alias?: string }`)
                    if (auto memberType = tupleMemberFitting(location, unionType, valueType))
                    {
                        CAST(value, location, memberType, value, genContext);
                        return V(builder.create<mlir_ts::CastOp>(location, type, value));
                    }

                    // a shape with an optional field given to a union with a member for each case of it
                    // (`{ foo?: number }` for `{ foo: number } | { foo?: undefined }`): which one is told by whether the
                    // field has a value (it was "'ts.Cast' op type ... can't be stored")
                    if (auto result = castOptionalFieldToUnionMember(location, unionType, value, genContext))
                    {
                        return *result;
                    }

                    // an object literal, a tuple or a class object given to a union of interfaces
                    // (`move({ swim: () => "s" })` for `Fish | Bird`): it becomes the first interface it has every member of, and the
                    // union's tag says which (`"swim" in a`)
                    if (auto memberType = interfaceMemberFitting(unionType, valueType))
                    {
                        CAST(value, location, memberType, value, genContext);
                        return V(builder.create<mlir_ts::CastOp>(location, type, value));
                    }

                    // one member and null (`{ k: number } | null`): what is not null is that member -
                    // an object literal `{ k: 5 }`, whose field is an s32, is converted to it
                    // (not an `any`, which may hold null: castAnyToNullable. A null given so to a `number | null` was the number 0)
                    if (!isa<mlir_ts::NullType>(valueType) && types.size() == 2
                        && (!isa<mlir_ts::AnyType>(valueType) || genContext.allowPartialResolve)
                        && llvm::any_of(types, [](mlir::Type subType) { return isa<mlir_ts::NullType>(subType); }))
                    {
                        auto memberType = isa<mlir_ts::NullType>(types[0]) ? types[1] : types[0];
                        CAST(value, location, memberType, value, genContext);
                        return V(builder.create<mlir_ts::CastOp>(location, type, value));
                    }

                    // an object literal given to a union of shapes told apart by a literal field (`{ kind: "a", method(a)
                    // {...} }` for `{ kind: "a"; method(x: string): number } | { kind: "b"; ... }`): the member its literal
                    // fields name - a literal with a method is an object, which no member's tuple is cast from ("can't
                    // be stored")
                    if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(valueType))
                    {
                        auto sourceType = valueType;
                        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(sourceType))
                        {
                            sourceType = objectType.getStorageType();
                        }

                        llvm::SmallVector<mlir_ts::FieldInfo> sourceFields;
                        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectStorageType>(sourceType)
                            && mlir::succeeded(mth.getFields(sourceType, sourceFields)))
                        {
                            mlir::Type namedMember;
                            auto ambiguous = false;
                            for (auto subType : types)
                            {
                                // (an object type by its fields: `{ op: l as "add" }` for a `{ op: "push" } | { op: "add" | "sub" }`, #3034)
                                llvm::SmallVector<mlir_ts::FieldInfo> memberFields;
                                auto shape = objectTypesAsTuples(subType);
                                if (!isa<mlir_ts::TupleType>(shape) || mlir::failed(mth.getFields(shape, memberFields)))
                                {
                                    continue;
                                }

                                auto named = false;
                                auto conflicts = false;
                                for (auto &memberField : memberFields)
                                {
                                    // (a field of two kinds, `k: "add" | "mul"`, is one of them, #2749)
                                    SmallVector<mlir_ts::LiteralType> memberLiterals;
                                    if (!isOneOfLiterals(mth.stripOptionalType(memberField.type), memberLiterals))
                                    {
                                        continue;
                                    }

                                    for (auto &sourceField : sourceFields)
                                    {
                                        if (sourceField.id != memberField.id)
                                        {
                                            continue;
                                        }

                                        SmallVector<mlir_ts::LiteralType> sourceLiterals;
                                        if (isOneOfLiterals(sourceField.type, sourceLiterals) && eachIsAmong(sourceLiterals, memberLiterals))
                                        {
                                            named = true;
                                        }
                                        else
                                        {
                                            conflicts = true;
                                        }
                                    }
                                }

                                if (named && !conflicts)
                                {
                                    ambiguous = ambiguous || !!namedMember;
                                    namedMember = subType;
                                }
                            }

                            if (namedMember && !ambiguous)
                            {
                                CAST(value, location, namedMember, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }

                            // no literal names one: a field the value has that a member has as `never` rules that member
                            // out (`{ href: "..." }` for `{ href: string } | { href?: never }`); the one member left
                            mlir::Type left;
                            auto leftCount = 0;
                            auto ruledOut = 0;
                            for (auto subType : types)
                            {
                                llvm::SmallVector<mlir_ts::FieldInfo> memberFields;
                                auto shape = objectTypesAsTuples(subType);
                                if (!isa<mlir_ts::TupleType>(shape) || mlir::failed(mth.getFields(shape, memberFields)))
                                {
                                    leftCount = -1;
                                    break;
                                }

                                auto givesNever = llvm::any_of(memberFields, [&](auto &memberField) {
                                    return mth.isNeverField(memberField.type)
                                           && llvm::any_of(sourceFields, [&](auto &sourceField) { return sourceField.id == memberField.id; });
                                });
                                if (givesNever)
                                {
                                    ruledOut++;
                                    continue;
                                }

                                left = subType;
                                leftCount++;
                            }

                            if (leftCount == 1 && ruledOut > 0)
                            {
                                CAST(value, location, left, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    // an object asserted to be of a union of object types (`o as Shape`, o a `{ kind: string; r: number }`): the one
                    // member whose required fields it all has (#1597). What its literal fields hold is what the program says it is
                    if (valueIsAsserted && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(valueType))
                    {
                        llvm::SmallVector<mlir_ts::FieldInfo> sourceFields;
                        if (mlir::succeeded(mth.getFields(valueType, sourceFields, true)))
                        {
                            mlir::Type fitting;
                            auto fittingCount = 0;
                            for (auto subType : types)
                            {
                                llvm::SmallVector<mlir_ts::FieldInfo> memberFields;
                                if (!isa<mlir_ts::TupleType, mlir_ts::ObjectType>(subType)
                                    || mlir::failed(mth.getFields(subType, memberFields, true)))
                                {
                                    continue;
                                }

                                auto hasAll = llvm::all_of(memberFields, [&](auto &memberField) {
                                    return memberField.isConditional || isa<mlir_ts::OptionalType>(memberField.type)
                                           || llvm::any_of(sourceFields, [&](auto &sourceField) { return sourceField.id == memberField.id; });
                                });
                                if (hasAll)
                                {
                                    fitting = subType;
                                    fittingCount++;
                                }
                            }

                            if (fittingCount == 1)
                            {
                                MLIRValueGuard<bool> valueGuard(valueIsAsserted, false);
                                CAST(value, location, fitting, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    // an array given to a union with one array in it (`f(["a"])` for `["a"] | I`, whose `["a"]` is an array of
                    // "a"): that array, its elements converted (it was "'ts.Cast' op type [const_array] can't be stored")
                    if (isa<mlir_ts::ConstArrayType, mlir_ts::ArrayType>(valueType))
                    {
                        mlir::Type arrayMember;
                        auto arrayMembers = 0;
                        for (auto subType : types)
                        {
                            if (isa<mlir_ts::ArrayType>(subType))
                            {
                                arrayMember = subType;
                                arrayMembers++;
                            }
                        }

                        if (arrayMembers == 1)
                        {
                            CAST(value, location, arrayMember, value, genContext);
                            return V(builder.create<mlir_ts::CastOp>(location, type, value));
                        }
                    }

                    // an object literal or a tuple given to a union with `Object` (`object`), `any` or `unknown` in it
                    // (`const x: Object | string = { x: 0 }`): that member takes it (it was "'ts.Cast' op type
                    // [const_tuple] can't be stored")
                    // (and an object of a class: no class or interface of the union takes it, seen above, #2950)
                    if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::ClassType>(valueType))
                    {
                        for (auto subType : types)
                        {
                            auto objectType = dyn_cast<mlir_ts::ObjectType>(subType);
                            if ((objectType && isa<mlir_ts::AnyType>(objectType.getStorageType()))
                                || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(subType))
                            {
                                CAST(value, location, subType, value, genContext);
                                return V(builder.create<mlir_ts::CastOp>(location, type, value));
                            }
                        }
                    }

                    // an object literal with the fields of several members ("'ts.Cast' op type [const_tuple] can't be stored", #2925)
                    EXIT_IF_FAILED(checkFieldsOfOneMember(location, unionType, valueType, tried.front(), true))

                    // a class object, a class itself (`inject(Store)` for `A | B`) or an interface that is
                    // none of the union's types and fits none of its interfaces: the cast made of it was
                    // refused only when the module was verified ("module verification error")
                    // (and an object literal given to a union of classes)
                    if (isa<mlir_ts::ClassType, mlir_ts::ClassValueType, mlir_ts::InterfaceType>(valueType)
                        || (!valueFields.empty() && llvm::all_of(types, [](mlir::Type member) { return isa<mlir_ts::ClassType>(member); })))
                    {
                        // said in the discovery pass too: a function body failing there is not compiled again,
                        // and "failed statement" was all that was left
                        emitError(location) << TSLANG_CODE(20367) << "type '" << to_print(valueType) << "' can't be given for '"
                                            << to_print(type) << "': it is none of the union's types";
                        return mlir::failure();
                    }
                }
                else
                {
                    return V(builder.create<mlir_ts::CastOp>(location, type, value));
                }
            }
        }

        return std::nullopt;
    }

    // `T | null` without a tag is T's own pointer, and null only there for the checker (strict null
    // checks). A value of another type becomes a T first - an object literal an interface, a const
    // array an array - the way it would be cast to T alone: cast straight to the union, that
    // conversion was left undone for the lowering, which can't do it.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castToNullableUnionType(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        if (!unionType)
        {
            return std::nullopt;
        }

        mlir::Type baseType;
        if (mth.isUnionTypeNeedsTag(location, unionType, baseType) || !baseType || baseType == valueType)
        {
            return std::nullopt;
        }

        // `C | null` given to `I | null`: both are stored as their one member (null is a null pointer
        // in it), so this is the class-to-interface cast of `C` to `I`. A plain cast read the class
        // pointer as an interface. `J | null` given to `I | null` is likewise the cast of `J` to `I`,
        // which gives an `I` that `J` does not extend a vtable of its own (castInterfaceToInterface).
        if (auto srcUnionType = dyn_cast<mlir_ts::UnionType>(valueType); srcUnionType && isa<mlir_ts::InterfaceType>(baseType))
        {
            mlir::Type srcBaseType;
            if (mth.isUnionTypeNeedsTag(location, srcUnionType, srcBaseType)
                || !isa_and_nonnull<mlir_ts::ClassType, mlir_ts::InterfaceType>(srcBaseType))
            {
                return std::nullopt;
            }

            auto member = builder.create<mlir_ts::GetValueFromUnionOp>(location, srcBaseType, value);
            CAST_A(casted, location, baseType, member, genContext);
            return V(builder.create<mlir_ts::CastOp>(location, type, casted));
        }

        // `{ n: int } | null` (what `c ? null : { n: i }` is by itself, where nothing gives the literal a type: an argument
        // of push) given to `{ n: number } | null`: both are a pointer to their object or null, and the objects differ -
        // the pointer was taken as it was, and the int read as a number (#2588). Null stays null; an object is cast, as
        // one given by itself is.
        if (auto srcUnionType = dyn_cast<mlir_ts::UnionType>(valueType); srcUnionType && isa<mlir_ts::ObjectType>(baseType))
        {
            mlir::Type srcBaseType;
            if (!mth.isUnionTypeNeedsTag(location, srcUnionType, srcBaseType) && srcBaseType && srcBaseType != baseType
                && isa<mlir_ts::ObjectType>(srcBaseType))
            {
                auto isNull = mlirGenIsNullish(location, value, genContext);
                if (!isNull)
                {
                    return std::nullopt;
                }

                return conditionalValue(location, isNull,
                    [&]() -> ValueOrLogicalResult {
                        auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                        return V(builder.create<mlir_ts::CastOp>(location, type, nullValue));
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        auto member = builder.create<mlir_ts::GetValueFromUnionOp>(location, srcBaseType, value);
                        CAST_A(casted, location, baseType, member, genContext);
                        return V(builder.create<mlir_ts::CastOp>(location, type, casted));
                    });
            }
        }

        // null given to `I | null` is the null interface, as null given to `I` is (castToInterfaceSpecialCases); to
        // `unknown | null` (`a ? b : null` of `b: unknown`) the box of null, as null given to `unknown` is - a null
        // pointer was read as a box: `u === null` was false, and the JIT crashed reading it
        if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(valueType)
            && isa<mlir_ts::InterfaceType, mlir_ts::UnknownType, mlir_ts::AnyType>(baseType))
        {
            auto casted = cast(location, baseType, value, genContext, /*disableStrictNullCheck=*/true);
            EXIT_IF_FAILED_OR_NO_VALUE(casted)
            return V(builder.create<mlir_ts::CastOp>(location, type, V(casted)));
        }

        if (isa<mlir_ts::NullType>(valueType) || isa<mlir_ts::UndefinedType>(valueType) || isa<mlir_ts::AnyType>(valueType)
            || isa<mlir_ts::OptionalType>(valueType) || isa<mlir_ts::UnionType>(valueType))
        {
            return std::nullopt;
        }

        auto types = unionType.getTypes();
        if (std::find(types.begin(), types.end(), valueType) != types.end())
        {
            return std::nullopt;
        }

        CAST(value, location, baseType, value, genContext);
        return V(builder.create<mlir_ts::CastOp>(location, type, value));
    }

    // `number | null`, `{ k: number } | null`: a value type or null is a union with a tag - one member
    // and null. castFromUnion turns every member into the target type, and null is not a boolean
    // ("can't cast from 'null' to 'boolean'"), nor does it know an object type at all. Tested for
    // truth it is false when it holds null, as text it is "null". Anything else stays with
    // castFromUnion: `let x: number = n` is refused, as TypeScript refuses it - a narrowing or `n!`
    // reads the member.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castFromNullableUnion(mlir::Location location, mlir::Type type, mlir::Value value, mlir_ts::UnionType unionType, const GenContext &genContext)
    {
        if (!isa<mlir_ts::BooleanType>(type) && !isa<mlir_ts::StringType>(type))
        {
            return std::nullopt;
        }

        mlir::Type memberType;
        auto hasNull = false;
        for (auto subType : unionType.getTypes())
        {
            if (isa<mlir_ts::NullType>(subType))
            {
                hasNull = true;
                continue;
            }

            if (memberType)
            {
                return std::nullopt;
            }

            memberType = subType;
        }

        if (!hasNull || !memberType)
        {
            return std::nullopt;
        }

        auto readMember = [&]() { return V(builder.create<mlir_ts::GetValueFromUnionOp>(location, memberType, value)); };

        auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
        auto isNull = builder.create<mlir_ts::LogicalBinaryOp>(
            location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), value, nullValue);

        MLIRCodeLogicHelper mclh(builder, location, compileOptions);
        return mclh.conditionalValue(isNull,
            [&]() -> ValueOrLogicalResult {
                if (isa<mlir_ts::BooleanType>(type))
                {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(false)));
                }

                return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("null")));
            },
            [&](mlir::Type) -> ValueOrLogicalResult {
                return cast(location, type, readMember(), genContext);
            });
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castFromSourceSpecialCases(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType, const GenContext &genContext)
    {
        // the text of a union's literal member (`"s" | number`) read as a string, or tested for truth: the member read as a
        // string. Read as the literal and cast, -mm=own took the text for another value than the union's (#2842)
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(valueType);
            literalType && isa<mlir_ts::StringType>(literalType.getElementType()) && isa<mlir_ts::StringType, mlir_ts::BooleanType>(type))
        {
            if (auto memberOp = value.getDefiningOp<mlir_ts::GetValueFromUnionOp>())
            {
                auto text = V(builder.create<mlir_ts::GetValueFromUnionOp>(location, literalType.getElementType(), memberOp.getIn()));
                if (type == literalType.getElementType())
                {
                    return text;
                }

                return cast(location, type, text, genContext);
            }
        }

        // union type to <basic type>
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(valueType))
        {
            // union -> any will be done later in CastLogic
            auto toAny = dyn_cast<mlir_ts::AnyType>(type);
            mlir::Type baseType;
            if (!toAny && mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                // widened to a union that has every member of this one (`flag && a && b` widens
                // `null | boolean | A` to `null | boolean | A | B`): the value keeps its tag and its
                // bytes, which the lowering carries over; tested at run time by `___cast` instead,
                // its result was a new value that -mm=own took for one stored (TSLANG 45)
                if (auto resUnionType = dyn_cast<mlir_ts::UnionType>(type))
                {
                    // (a literal's type is held and tagged as the type it is of: `"s" | number` given to a `string | number`
                    // went through a generated function that asked for each member, and -mm=own refused what it gave, #2842)
                    auto resTypes = resUnionType.getTypes();
                    if (llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                            return llvm::is_contained(resTypes, member) || llvm::is_contained(resTypes, mth.stripLiteralType(member));
                        }))
                    {
                        return std::nullopt;
                    }
                }

                // every member a class that is or derives from the class cast to (`c ? new Sq(1) :
                // new Ci(1)` given to a `Shape`): the union holds a pointer to one of them, read as
                // the base - an upcast. Through `___cast` the result was a call's, which -mm=own
                // took for a borrow of the union and refused to return or store.
                if (auto classType = dyn_cast<mlir_ts::ClassType>(type);
                    classType && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                        auto memberClass = dyn_cast<mlir_ts::ClassType>(member);
                        if (!memberClass)
                        {
                            return false;
                        }

                        if (memberClass == classType)
                        {
                            return true;
                        }

                        auto memberInfo = getClassInfoByFullName(memberClass.getName().getValue());
                        return memberInfo && memberInfo->hasBase(classType);
                    }))
                {
                    return V(builder.create<mlir_ts::GetValueFromUnionOp>(location, type, value));
                }

                // a class, or an interface, of a union of interfaces (`v` of `IA | IB` after `v instanceof A`, or
                // `<IB>v`): every interface is held alike, `{vtable, this}`, read as the first and converted as an
                // interface is - read as the class, the vtable was taken for the object (TSLANG 112)
                if (isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(type))
                {
                    mlir::Type interfaceMember;
                    auto onlyInterfaces = llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                        if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
                        {
                            return true;
                        }

                        if (isa<mlir_ts::InterfaceType>(member))
                        {
                            interfaceMember = interfaceMember ? interfaceMember : member;
                            return true;
                        }

                        return false;
                    });
                    // one of them (`<IB>v`) is the payload as it is
                    if (onlyInterfaces && interfaceMember && llvm::is_contained(unionType.getTypes(), type))
                    {
                        return V(builder.create<mlir_ts::GetValueFromUnionOp>(location, type, value));
                    }

                    if (onlyInterfaces && interfaceMember)
                    {
                        auto interfaceValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, interfaceMember, value);
                        return cast(location, type, interfaceValue, genContext);
                    }
                }

                if (auto result = castFromNullableUnion(location, type, value, unionType, genContext))
                {
                    return *result;
                }

                return castFromUnion(location, type, value, genContext);
            }

            // `(() => number) | null` has no tag either: the function's code was read as the text (#2782)
            if (mlir::failed(verifyFunctionsAreNoText(location, type, unionType)))
            {
                return mlir::failure();
            }

            // ...and a @value type's `T | null` stored as T (MLIRTypeHelper::getValueNullNiche): null
            // is "null", not T's fields read from a zeroed T
            if (isa<mlir_ts::StringType>(type)
                && isa<mlir_ts::ClassType, mlir_ts::ValueType, mlir_ts::ArrayType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(baseType)
                && llvm::any_of(unionType.getTypes(), [](auto subType) { return isa<mlir_ts::NullType>(subType); }))
            {
                return castNullableToString(location, type, value, baseType, genContext);
            }

            // A union of literals, as `c ? 1 : 0` is (`0 | 1`), is stored as its literals' type: cast
            // it to that type first. Cast straight to another type (`index`, a tuple field's type),
            // it reached the lowering as a union, which sign-extended the union itself.
            if (!toAny)
            {
                if (auto literalBaseType = getLiteralUnionBaseType(location, valueType); literalBaseType && literalBaseType != type)
                {
                    CAST_A(baseValue, location, literalBaseType, value, genContext);
                    return cast(location, type, baseValue, genContext);
                }
            }
        }

        // TODO: issue is with casting to Boolean type from union type for example, you need to cast optional type to boolean to check value
        // get rid of using "OptionalType" and use Union for it with "| undefined"
        // unwrapping optional value to work with union inside, we need it as ' | undefined ' is part of union type
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(valueType))
        {
            // ...but not a @value type's that may be missing put into a string: undefined is "undefined",
            // not the default of its union (a zeroed value, read as null or as T's fields) - below
            auto missingValueToString =
                isa<mlir_ts::StringType>(type) && MLIRTypeHelper::getMissingValueElement(optType);
            // ...nor its truth: the default of a union is zeroed, its type "undefined", and that is
            // not null, so `while (curr)` over a `null | { ... }` that has none was true (below, a
            // missing value is false) - nor its text: `print(u)` of a `string | number | undefined` that has none
            // gave the union's default ("0", and a "casting from optional" warning), not "undefined" (below)
            if (isa<mlir_ts::UnionType>(optType.getElementType()) && !missingValueToString &&
                !isa<mlir_ts::BooleanType, mlir_ts::StringType>(type))
            {
                auto val = V(builder.create<mlir_ts::ValueOrDefaultOp>(location, optType.getElementType(), value));
                CAST_A(unwrappedValue, location, type, val, genContext);
                return unwrappedValue;
            }

            // a class object or null: the value, or null when there is none (`<T>data` of a `T |
            // undefined`). One select, not a branch: under -mm=own the result is a view of the optional,
            // the same block or none (spec 77), where a merge of two branches would hide whose it is
            if (type == optType.getElementType() && isa<mlir_ts::ClassType>(type))
            {
                auto valueOrDefault = builder.create<mlir_ts::ValueOrDefaultOp>(location, type, value);
                valueOrDefault->setAttr(EXPLICIT_CAST_ATTR_NAME, builder.getUnitAttr());
                return V(valueOrDefault);
            }

            // optional to value cast(when we change types)
            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, mlir_ts::BooleanType::get(builder.getContext()), value);

            MLIRCodeLogicHelper mclh(builder, location, compileOptions);
            auto castedVal = mclh.conditionalValue(hasValue,
                [&]() {
                    auto optValue = builder.create<mlir_ts::ValueOp>(location, optType.getElementType(), value);
                    return cast(location, type, optValue, genContext);
                },
                [&](mlir::Type trueType) {
                    if (mlir::isa<mlir_ts::StringType>(type))
                    {
                        auto undefValue = builder.create<mlir_ts::UndefOp>(location, mlir_ts::UndefinedType::get(builder.getContext()));
                        return V(cast(location, type, undefValue, genContext));
                    }

                    if (auto destOptType = mlir::isa<mlir_ts::OptionalType>(type))
                    {
                        auto destOptValue = builder.create<mlir_ts::OptionalUndefOp>(location, type);
                        return V(destOptValue);
                    }

                    auto defValue = builder.create<mlir_ts::DefaultOp>(location, type);
                    return V(defValue);
                });
            return castedVal;
        }

        // unboxing
        if (auto anyType = dyn_cast<mlir_ts::AnyType>(valueType))
        {
            // `<Record<string, number>>JSON.parse(t)`: a box of the ObjectDictionary<any> JSON.parse makes, given as a
            // dictionary of another value type, is a new one of its entries, each cast to that type. It was unboxed as
            // the other class and threw "Can't cast from any type" (#2060)
            if (auto classType = dyn_cast<mlir_ts::ClassType>(type); classType && !genContext.allowPartialResolve)
            {
                if (auto retyped = castAnyToRetypedDictionary(location, classType, value, genContext))
                {
                    return *retyped;
                }
            }

            if (isa<mlir_ts::NumberType>(type)
                || isa<mlir_ts::BooleanType>(type)
                || isa<mlir_ts::StringType>(type)
                || isa<mlir_ts::BigIntType>(type)
                || isa<mlir::IntegerType>(type)
                || isa<mlir::FloatType>(type)
                || isa<mlir_ts::ClassType>(type)
                // a Shared<T> handle (own spec 23.1) is checked by its `typeof` name, "object"
                || isa<mlir_ts::SharedType>(type)
                || isa<mlir_ts::WeakRefType>(type))
            {
                return castPrimitiveTypeFromAny(location, type, value, genContext);
            }

            // a function (user ruling 11-18): what is not one is a TypeError, not a call of garbage. One of another type is
            // called through its adapter (castAnyToFunction). Checked apart from the cast:
            // `typeof` narrows to an Opaque, and a closure read out as one lost what it captured. Under -mm=own the check is
            // given what `typeof` says, not a second reference to the box (#2898)
            if (isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type)
                && !genContext.allowPartialResolve && compileOptions.memoryModel == MemoryModelOwn && !isInHelperSource(location, genContext))
            {
                auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), value);
                auto functionName = builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr("function"));
                auto isFunction = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                    builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken), typeOfValue, functionName);
                if (mlir::failed(mlirGenCheckHolds(location, isFunction, "any_function_check", "the value of type any is not a function", genContext)))
                {
                    return mlir::failure();
                }

                // ...of the type asked for, where its result is read: with no adapters here, () => 8 called as a () => number gave
                // what was left in another register (#2906)
                // (an interface is held the same way whatever its name, and a union may be written as another: not looked at, as in
                // castAnyToFunction)
                auto results = mth.getReturnsFromFuncRef(type);
                auto isPlain = [](mlir::Type part) {
                    while (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(part))
                    {
                        part = arrayType.getElementType();
                    }

                    return isa_and_nonnull<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::ClassType>(part);
                };
                if (!results.empty() && isPlain(results.front()) && llvm::all_of(mth.getParamsFromFuncRef(type), isPlain))
                {
                    auto isOfType = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(type));
                    if (mlir::failed(mlirGenCheckHolds(location, isOfType, "any_function_type_check",
                                                       "the function in the value of type any is of another type", genContext)))
                    {
                        return mlir::failure();
                    }
                }
            }

            if (isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type)
                && !genContext.allowPartialResolve && compileOptions.memoryModel != MemoryModelOwn)
            {
                if (mlir::failed(mlirGenAnyCheckFunction(location, value, genContext)))
                {
                    return mlir::failure();
                }

                if (auto casted = castAnyToFunction(location, type, value, genContext))
                {
                    return *casted;
                }

                return V(builder.create<mlir_ts::CastOp>(location, type, value));
            }

            // `<any[]>a` of a box that holds an array of anything else (`[1, 2]`, `["a"]`): a new array of its elements,
            // each boxed. They were read as boxes, which crashed (#1707)
            // (`unknown[]` too, laid out as `any[]`: `if (Array.isArray(x)) flat(x)` of an `x: unknown` and a
            // `flat(a: unknown[])` read the s32s of `[2, 3]` as boxes, #1802)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && !genContext.allowPartialResolve
                && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(arrayType.getElementType()) && compileOptions.memoryModel != MemoryModelOwn
                && !isInHelperSource(location, genContext))
            {
                if (isa<mlir_ts::UnknownType>(arrayType.getElementType()))
                {
                    auto boxes = cast(location, getArrayType(getAnyType()), value, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(boxes)
                    return V(builder.create<mlir_ts::CastOp>(location, type, V(boxes)));
                }

                auto holdsBoxes = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                             mlir::TypeAttr::get(type));
                return conditionalValue(location, holdsBoxes,
                    [&]() -> ValueOrLogicalResult { return V(builder.create<mlir_ts::CastOp>(location, type, value)); },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        // (as the keys of the adapters: a name of its own for every local)
                        auto source = "function __any_to_array<TAnyToArray>(__value: TAnyToArray): any[] {\n"
                                      "    const __box = __value;\n"
                                      "    if (typeof __value == 'null' || typeof __value == 'undefined') return <any[]><any>null;\n"
                                      "    if (typeof __value != 'array') " + throwTypeErrorSource("the value of type any is not an array") + "\n"
                                      "    const __result: any[] = [];\n"
                                      "    let __index = 0;\n"
                                      "    for (const __key in __box) { __result.push(__box[__index]); __index++; }\n"
                                      "    return __result;\n"
                                      "}\n";
                        return callInspectHelper(location, "any_to_array", source, {value}, genContext);
                    });
            }

            // `const nums: number[] = JSON.parse("[1, 2.5]")`: a box that holds an any[] (JSON.parse's array, an array
            // of boxes) given as a T[] - each element read as T, as an any[] given so is (#1840). Its boxes were read
            // as Ts: numbers of garbage, an interface[] crashed (#1886)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && !genContext.allowPartialResolve
                && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(arrayType.getElementType()) && !castingAnyHoldingBoxes
                // (in the library not of a union or an array of elements - `flat`'s `(T | T[])[]` - a box is no such element to
                // read; a program's `JSON.parse(t) as number[][]` is)
                && (!isa<mlir_ts::UnionType, mlir_ts::ArrayType>(arrayType.getElementType())
                    || (!isLocationInDefaultLib(location) && !isInHelperSource(location, genContext)
                        && (!isa<mlir_ts::UnionType>(arrayType.getElementType())
                            || canCastAnyToUnion(location, mlir::cast<mlir_ts::UnionType>(arrayType.getElementType())))))
                && compileOptions.memoryModel != MemoryModelOwn
                // (in a helper too - `.unbox_interface`'s fields of a JSON.parse object, #1939 - of elements that make no
                // helper of their own to be read)
                && (!isInHelperSource(location, genContext)
                    || isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType>(arrayType.getElementType())))
            {
                auto boxesType = getArrayType(getAnyType());
                auto holdsBoxes = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                             mlir::TypeAttr::get(boxesType));
                return conditionalValue(location, holdsBoxes,
                    [&]() -> ValueOrLogicalResult {
                        mlir::Value boxes = builder.create<mlir_ts::CastOp>(location, boxesType, value);
                        return cast(location, type, boxes, genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        auto asItIs = [&]() -> ValueOrLogicalResult {
                            MLIRValueGuard<bool> guard(castingAnyHoldingBoxes);
                            castingAnyHoldingBoxes = true;
                            return cast(location, type, value, genContext);
                        };
                        // (objects of another layout, `const us: { n: number }[] = a` of `[{ n: 5 }]`, whose `n` is an s32, and
                        // the objects of an interface: read as they lay, their fields were garbage)
                        return isa<mlir_ts::ArrayType, mlir_ts::UnionType, mlir_ts::OptionalType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(
                                   arrayType.getElementType())
                                && !isInHelperSource(location, genContext)
                            ? castAnyToArrayByElements(location, arrayType, value, asItIs, genContext) : asItIs();
                    });
            }

            // -mm=own reads no `any` by its elements, so an array of objects of another layout is refused, not made of them:
            // read as it lay, a string field was garbage and freed twice. (An empty one is an array of any type)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && !genContext.allowPartialResolve && !castingAnyOfArrayChecked
                && compileOptions.memoryModel == MemoryModelOwn && !isInHelperSource(location, genContext) && !isLocationInDefaultLib(location)
                && isa<mlir_ts::ObjectType, mlir_ts::InterfaceType>(arrayType.getElementType()))
            {
                auto isOfType = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(arrayType));
                if (mlir::failed(mlirGenRefuseOtherLayout(location, value, isOfType, genContext)))
                {
                    return mlir::failure();
                }
            }

            // an array whose elements are laid out as another type's (#2199)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && !genContext.allowPartialResolve && !castingAnyOfArrayChecked)
            {
                if (auto result = castAnyToArrayChecked(location, arrayType, value, genContext))
                {
                    return *result;
                }
            }

            // `<number[]>a` of a box that holds an int[], as `[1, 2]` boxed does: its elements are converted, as an
            // object's are below. They were read as doubles (#1710)
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && !genContext.allowPartialResolve
                && isa<mlir_ts::NumberType>(arrayType.getElementType()))
            {
                auto intArrayType = getArrayType(builder.getIntegerType(32, true));
                auto holdsInts = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                            mlir::TypeAttr::get(intArrayType));
                auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{type}, holdsInts, true);

                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                mlir::Value ints = builder.create<mlir_ts::CastOp>(location, intArrayType, value);
                auto converted = cast(location, type, ints, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(converted)
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(converted)});

                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                mlir::Value same = builder.create<mlir_ts::CastOp>(location, type, value);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{same});

                builder.setInsertionPointAfter(ifOp);
                return V(ifOp.getResults().front());
            }

            // `JSON.parse('[["a", 1]]') as [string, number][]`: a box that holds an any[], its elements read as the tuple's, each
            // by its type - it was "not an object of type '[string, number]'" (#2122). An array of anything else too: a
            // literal, `const a: any = ["a", 1]`, is held as one of its elements' union (#2754)
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
                tupleType && tupleType.size() > 0 && !genContext.allowPartialResolve && !castingAnyHoldingBoxes
                && compileOptions.memoryModel != MemoryModelOwn && !isInHelperSource(location, genContext)
                && llvm::all_of(tupleType.getFields(), [](auto &field) { return !field.id && !field.isRest; }))
            {
                auto boxesType = getArrayType(getAnyType());
                return conditionalValue(location, holdsArray(location, value),
                    [&]() -> ValueOrLogicalResult {
                        auto boxesResult = cast(location, boxesType, value, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(boxesResult)
                        mlir::Value boxes = V(boxesResult);
                        SmallVector<mlir::Value> fields;
                        for (auto [index, field] : enumerate(tupleType.getFields()))
                        {
                            auto position = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(), mth.getIndexAttrValue(index));
                            auto element = [&]() -> ValueOrLogicalResult {
                                auto box = mlirGenElementAccess(location, boxes, position, false, genContext);
                                EXIT_IF_FAILED_OR_NO_VALUE(box)
                                return cast(location, field.type, V(box), genContext);
                            };

                            if (!isa<mlir_ts::OptionalType>(field.type))
                            {
                                auto fieldValue = element();
                                EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                                fields.push_back(V(fieldValue));
                                continue;
                            }

                            // (an optional one the array does not reach)
                            auto length = mlirGenPropertyAccessExpression(location, boxes, LENGTH_FIELD_NAME, false, genContext);
                            EXIT_IF_FAILED_OR_NO_VALUE(length)
                            CAST_A(lengthValue, location, mth.getIndexType(), V(length), genContext);
                            auto present = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), lengthValue, position);
                            auto fieldValue = conditionalValue(location, present, element, [&](mlir::Type) -> ValueOrLogicalResult {
                                return V(builder.create<mlir_ts::OptionalUndefOp>(location, field.type)); });
                            EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                            fields.push_back(V(fieldValue));
                        }

                        return V(builder.create<mlir_ts::CreateTupleOp>(location, tupleType, fields));
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        return castAnyToTupleOfNumbers(location, type, value, genContext);
                    });
            }

            if (isa<mlir_ts::TupleType>(type) && !genContext.allowPartialResolve)
            {
                return castAnyToTupleOfNumbers(location, type, value, genContext);
            }

            // an object type (object-literal references): a box of a tuple (a literal boxed as a value) is read as the
            // type's tuple, checked, and made an object; a box of an object is the object
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type); objectType && !genContext.allowPartialResolve
                && isa<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                return castAnyToObjectOfTuple(location, objectType, value, genContext);
            }

            // a union of object shapes (`<Shape>a`): the shape whose layout the box's tuple has, the last
            // one checked as one tuple is (TSLANG 165; it was "can't be stored")
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && !genContext.allowPartialResolve
                && unionType.getTypes().size() > 1
                && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return isa<mlir_ts::TupleType>(objectTypesAsTuples(member)); }))
            {
                return castAnyToUnionOfTuples(location, unionType, value, genContext);
            }

            // a union of primitives (`const v: number | string = a`): the member whose tag the box has
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type); unionType && !genContext.allowPartialResolve)
            {
                if (auto result = castAnyToRecursiveUnion(location, unionType, value, genContext))
                {
                    return *result;
                }

                if (auto result = castAnyToUnionOfInterfaces(location, unionType, value, genContext))
                {
                    return *result;
                }

                if (auto result = castAnyToUnionOfPrimitives(location, unionType, value, genContext))
                {
                    return *result;
                }

                if (auto result = castAnyToNullable(location, unionType, value, genContext))
                {
                    return *result;
                }

                // a union with `unknown` (or `any`) in it (`0 | unknown`, `(b ?? null) ?? 0` of `b: unknown`): what the
                // box holds is that member, which takes anything (it was "'ts.Cast' op type ['!ts.any'] can't be
                // stored")
                for (auto member : unionType.getTypes())
                {
                    if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(member))
                    {
                        mlir::Value memberValue = value;
                        if (memberValue.getType() != member)
                        {
                            memberValue = builder.create<mlir_ts::CastOp>(location, member, memberValue);
                        }

                        return V(builder.create<mlir_ts::CastOp>(location, type, memberValue));
                    }
                }
            }
        }

        // opaque to hybrid func
        if (auto opaqueType = dyn_cast<mlir_ts::OpaqueType>(valueType))
        {
            if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
            {
                return V(builder.create<mlir_ts::CastOp>(location, type, value));
            }

            if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(type))
            {
                auto funcValue = builder.create<mlir_ts::CastOp>(
                    location,
                    mlir_ts::FunctionType::get(builder.getContext(), hybridFuncType.getInputs(), hybridFuncType.getResults(),
                                               hybridFuncType.isVarArg(), hybridFuncType.isCVarArg()),
                    value);
                return V(builder.create<mlir_ts::CastOp>(location, type, funcValue));
            }
        }

        return std::nullopt;
    }

    // Names the part of the signature that does not match, rather than only the two types. The return
    // type is the common one: an integer literal is `s32` here, so a function with an inferred return
    // (`function one() { return 1; }` is `() => s32`) does not match `() => number` - hence the hint to
    // declare the return type.
    void MLIRGenImpl::emitFunctionTypeMismatch(mlir::Location location, mlir::Type valueType, mlir::Type type, MatchResult match,
                                               bool ownAdapterRefused)
    {
        auto inFuncType = mth.GetFunctionType(valueType);
        auto resFuncType = mth.GetFunctionType(type);

        auto diag = emitError(location) << TSLANG_CODE(20368) << "can't assign '" << to_print(valueType) << "' to '" << to_print(type) << "'";
        switch (match.result)
        {
        case MatchResultType::NotMatchArgCount:
        {
            // the arguments a caller gives: a bound function's `this` is not one of them
            auto visibleCount = [](mlir::Type type, mlir_ts::FunctionType funcType) {
                auto count = funcType.getNumInputs();
                return isa<mlir_ts::BoundFunctionType>(type) && count > 0 ? count - 1 : count;
            };

            diag << ": it takes " << visibleCount(valueType, inFuncType) << " argument(s), " << visibleCount(type, resFuncType)
                 << " expected";
            break;
        }
        case MatchResultType::NotMatchArg:
            diag << ": argument #" << (match.index + 1) << " does not match";
            break;
        case MatchResultType::NotMatchResultCount:
            diag << ": one returns a value and the other does not";
            break;
        case MatchResultType::NotMatchResult:
            if (match.index < inFuncType.getNumResults() && match.index < resFuncType.getNumResults())
            {
                auto inResultType = inFuncType.getResult(match.index);
                auto resResultType = resFuncType.getResult(match.index);
                diag << ": return type '" << to_print(inResultType) << "' is not '" << to_print(resResultType)
                     << "'. Declare the return type to get one, for example 'function f(): "
                     << to_print(resResultType) << "'";
            }
            else
            {
                diag << ": the return types do not match";
            }

            break;
        default:
            break;
        }

        if (ownAdapterRefused)
        {
            diag << " (under -mm=own a function value read at run time - a parameter, a variable, a method - is not "
                    "given as another function type yet)";
        }
    }

    // no result and a `void` one are the same (a declared `=> void` keeps its result)
    static bool isVoidResults(mlir::TypeRange results)
    {
        return results.empty() || (results.size() == 1 && isa<mlir_ts::VoidType>(results.front()));
    }

    // a parameter a caller may leave out: `undefined` is given for it
    static bool takesUndefined(mlir::Type type)
    {
        if (isa<mlir_ts::OptionalType, mlir_ts::UndefinedType, mlir_ts::AnyType, mlir_ts::UnknownType>(type))
        {
            return true;
        }

        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        return unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type t) { return isa<mlir_ts::UndefinedType>(t); });
    }

    // a result a function type takes as it is, widened: `string` for `string | number`, `T | undefined`, `any`
    static bool resultWidensTo(mlir::Type from, mlir::Type to)
    {
        // a function that never returns (`fail(m): never`) is one returning anything (`withFew([1], id, fail)` of
        // `haveNone: (reason: string) => r` with r an `s32[]`): its adapter gives no value back, as it never returns
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(to) || isa<mlir_ts::NeverType>(from))
        {
            return true;
        }

        // a type guard (`v is T`) is a boolean to whoever calls it as a function value (`xs.filter(isDefined)`)
        if (isa<mlir_ts::TypePredicateType>(from) && isa<mlir_ts::BooleanType>(to))
        {
            return true;
        }

        // an integer (`() => 0` returns an s32) is a number to whoever reads it as one (`(v: any) => number`)
        // (an `index` as well: `() => s.length`)
        // (and a number is a float of a typed array's element, or one a number: `new Float32Array(2).map(sq)`, #2717)
        if ((isa<mlir::IntegerType, mlir::IndexType>(from) && isa<mlir_ts::NumberType, mlir::FloatType>(to))
            || (isa<mlir_ts::NumberType>(from) && isa<mlir::FloatType>(to))
            || (isa<mlir::FloatType>(from) && isa<mlir_ts::NumberType>(to)))
        {
            return true;
        }

        // a literal, or one of several (`(a, b) => a < b ? -1 : a > b ? 1 : 0`), is its type (#2206)
        if (auto baseType = MLIRTypeHelper::literalsBaseType(from); baseType != from)
        {
            return baseType == to || resultWidensTo(baseType, to);
        }

        // an `any` result is whatever the caller reads it as (`(v: any) => any` given as `(v: any) => string`, as
        // TypeScript allows): the adapter casts it, checked at run time
        if (isa<mlir_ts::AnyType>(from) && !isa<mlir_ts::VoidType>(to))
        {
            return true;
        }

        // a function (a closure) where the type returns an interface of one call signature that stays one (interfaces
        // naming each other: `interface A { (x: number): B }`, `interface B { (s: string): A }`): the adapter casts it,
        // the function becoming the interface's `.call` (castToInterfaceSpecialCases). An arrow with typed parameters
        // and no result type given as A returns the closure it makes, not a B ("return type ... is not 'B'")
        if (isa<mlir_ts::InterfaceType>(to)
            && isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(from))
        {
            return true;
        }

        // a class's instance, or another interface, where the type returns an interface (`function* fib()` given as a
        // `() => Iterable<number>`, #3036): the adapter casts it as `const i: I = make()` is, which says what does not fit
        // (and a class's where it returns a class: a subclass's instance is one of its base)
        if (isa<mlir_ts::InterfaceType, mlir_ts::ClassType>(to) && isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(from)
            && !(isa<mlir_ts::ClassType>(to) && isa<mlir_ts::InterfaceType>(from)))
        {
            return true;
        }

        // (...and one of several, `(v) => p(v) ? this : new N<T>()` for a `(v: T) => O<T>`, #3037)
        if (auto fromUnion = dyn_cast<mlir_ts::UnionType>(from); fromUnion && isa<mlir_ts::InterfaceType, mlir_ts::ClassType>(to)
            && llvm::all_of(fromUnion.getTypes(), [&](mlir::Type member) {
                   return member == to || (isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(member) && resultWidensTo(member, to)); }))
        {
            return true;
        }

        // `const build = () => ({ user: "d", hits: 1 })` given as a `() => S`: the object is what a `const s: S = build()` makes
        // of it (#2991)
        auto fieldsOf = [](mlir::Type type) {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
            auto tupleType = dyn_cast<mlir_ts::TupleType>(objectType ? objectType.getStorageType() : type);
            return tupleType ? tupleType.getFields() : ArrayRef<mlir_ts::FieldInfo>();
        };
        auto hasNames = [](ArrayRef<mlir_ts::FieldInfo> fields) {
            return !fields.empty() && llvm::all_of(fields, [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); });
        };
        if (auto fromFields = fieldsOf(from); hasNames(fromFields))
        {
            if (isa<mlir_ts::InterfaceType>(to))
            {
                return true;
            }

            if (auto toFields = fieldsOf(to); isa<mlir_ts::ObjectType>(to) && hasNames(toFields))
            {
                return llvm::all_of(toFields, [&](auto &field) {
                    auto given = llvm::find_if(fromFields, [&](auto &other) { return other.id == field.id; });
                    return given == fromFields.end() ? isa<mlir_ts::OptionalType>(field.type)
                                                     : given->type == field.type || resultWidensTo(given->type, field.type);
                });
            }
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(to))
        {
            // (`() => s32 | undefined` for a `() => number | undefined`)
            auto fromOptional = dyn_cast<mlir_ts::OptionalType>(from);
            auto fromType = fromOptional ? fromOptional.getElementType() : from;
            return optionalType.getElementType() == fromType || resultWidensTo(fromType, optionalType.getElementType());
        }

        auto unionType = dyn_cast<mlir_ts::UnionType>(to);
        if (!unionType)
        {
            return false;
        }

        // (`c ? () => "s" : () => 3` returns a `string | s32`, given as one that returns a `string | number`, #2686)
        auto isMember = [&](mlir::Type type) {
            return llvm::is_contained(unionType.getTypes(), type)
                   // (`{ u: string; h: s32 } | null` for `S | null`, one of whose members it is)
                   // (and a class's instance for `I | null`, #3036)
                   || ((!fieldsOf(type).empty() || isa<mlir_ts::ClassType>(type)) && llvm::count_if(unionType.getTypes(), [&](mlir::Type member) {
                          return resultWidensTo(type, member); }) == 1)
                   || (isa<mlir::IntegerType, mlir::IndexType>(type)
                       && llvm::any_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::NumberType>));
        };
        auto fromUnion = dyn_cast<mlir_ts::UnionType>(from);
        return fromUnion ? llvm::all_of(fromUnion.getTypes(), isMember) : isMember(from);
    }

    // whether the parameter `srcInput` is an optional that takes a value of `valueType`: the same type, a `number`
    // taking an integer, or one taking a literal of its type (`(max = 3) => ...` given as `(max: 1 | 2) => void`)
    static bool isOptionalTaking(mlir::Type srcInput, mlir::Type valueType)
    {
        auto optionalType = dyn_cast<mlir_ts::OptionalType>(srcInput);
        // (an integer that may be undefined where it takes a number that may be: `[0, undefined, 2].map(f)` of an
        // `f(x: number | undefined)`, #2155)
        if (auto optionalValue = dyn_cast<mlir_ts::OptionalType>(valueType); optionalValue && optionalType)
        {
            valueType = optionalValue.getElementType();
        }

        if (optionalType && optionalType.getElementType() != valueType)
        {
            valueType = MLIRTypeHelper::literalsBaseType(valueType);
        }

        // (and a number where it takes an optional integer - `["10", "10"].map(parseInt)`, its radix the index the
        // caller gives (#1827): converted, as the call `parseInt(s, i)` converts it)
        return optionalType
            && (optionalType.getElementType() == valueType
                || (isa<mlir_ts::NumberType>(optionalType.getElementType()) && isa<mlir::IntegerType, mlir::FloatType>(valueType))
                || (isa<mlir::IntegerType>(optionalType.getElementType()) && isa<mlir_ts::NumberType>(valueType)));
    }

    // `[0, 5].map(f)` of an `f(c: Color)`: a number given where the function takes an enum of numbers (#2207)
    static bool enumOfNumbers(mlir::Type srcInput, mlir::Type destInput)
    {
        auto enumType = dyn_cast<mlir_ts::EnumType>(srcInput);
        return enumType && isa<mlir::IntegerType, mlir_ts::NumberType>(destInput)
            && isa<mlir::IntegerType, mlir_ts::NumberType>(MLIRTypeHelper::literalsBaseType(enumType.getElementType()));
    }

    // An object of the same fields whose numbers are integers in what the caller gives (`{ x: s32 }`, an untyped literal's
    // element, USER RULING 2026-12-12) where the function takes numbers (`{ x: number }`): converted by the adapter's call
    // (#1887: `raw.map(Pt.from)` of a `from(o: { x: number })`)
    static bool objectNumbersWiden(mlir::Type srcInput, mlir::Type destInput)
    {
        auto srcObject = dyn_cast<mlir_ts::ObjectType>(srcInput);
        auto destObject = dyn_cast<mlir_ts::ObjectType>(destInput);
        auto srcTuple = srcObject ? dyn_cast<mlir_ts::TupleType>(srcObject.getStorageType()) : mlir_ts::TupleType();
        auto destTuple = destObject ? dyn_cast<mlir_ts::TupleType>(destObject.getStorageType()) : mlir_ts::TupleType();
        if (!srcTuple || !destTuple || srcTuple.size() != destTuple.size())
        {
            return false;
        }

        auto widens = false;
        for (auto [srcField, destField] : llvm::zip(srcTuple.getFields(), destTuple.getFields()))
        {
            if (srcField.id != destField.id)
            {
                return false;
            }

            if (srcField.type == destField.type)
            {
                continue;
            }

            if (!isa<mlir_ts::NumberType>(srcField.type) || !isa<mlir::IntegerType>(destField.type))
            {
                return false;
            }

            widens = true;
        }

        return widens;
    }

    // A union of object shapes where the caller gives the same shapes with their literals widened (`{ t: string; l: string } |
    // { t: string; n: string }`, the element of an untyped array of actions, given to an `f(p: Action)`, #2277): converted by
    // the adapter's call, as an arrow around it is
    static bool shapesOfSameFields(mlir::Type srcInput, mlir::Type destInput)
    {
        auto srcUnion = dyn_cast<mlir_ts::UnionType>(srcInput);
        auto destUnion = dyn_cast<mlir_ts::UnionType>(destInput);
        if (!srcUnion || !destUnion || srcUnion.getTypes().size() != destUnion.getTypes().size())
        {
            return false;
        }

        auto fieldsOf = [](mlir::Type member) {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
            auto tupleType = dyn_cast<mlir_ts::TupleType>(objectType ? objectType.getStorageType() : member);
            return tupleType ? tupleType.getFields() : ArrayRef<mlir_ts::FieldInfo>();
        };
        return llvm::all_of(destUnion.getTypes(), [&](mlir::Type destMember) {
            auto destFields = fieldsOf(destMember);
            return !destFields.empty() && llvm::count_if(srcUnion.getTypes(), [&](mlir::Type srcMember) {
                auto srcFields = fieldsOf(srcMember);
                return srcFields.size() == destFields.size() && llvm::all_of(llvm::zip(srcFields, destFields), [](auto pair) {
                    auto &[srcField, destField] = pair;
                    // (or an integer where the function's shape has a number, `r: 1` of an untyped literal, #2327)
                    return srcField.id == destField.id
                        && (MLIRTypeHelper::literalsBaseType(srcField.type) == MLIRTypeHelper::literalsBaseType(destField.type)
                            || (isa<mlir_ts::NumberType>(srcField.type)
                                && isa<mlir::IntegerType>(MLIRTypeHelper::literalsBaseType(destField.type))));
                });
            }) == 1;
        });
    }

    // A `(s: string) => ...` given where the caller has a `string | undefined`: a match's groups, which TypeScript types as
    // strings (`m.slice(1).map((s: string) => s.length)`, #2125). The adapter gives "" for one that is undefined
    static bool textOfOptionalText(mlir::Type srcInput, mlir::Type destInput)
    {
        auto optionalType = dyn_cast<mlir_ts::OptionalType>(destInput);
        return isa<mlir_ts::StringType>(srcInput) && optionalType && isa<mlir_ts::StringType>(optionalType.getElementType());
    }

    // Whether a function with the parameters `srcInputs` (those a caller gives) and the results `srcResults` can be
    // given as one with `destInputs` and `destResults` through an adapter that calls it - and needs one: fewer
    // parameters ignore the rest of the arguments, as JavaScript does; more are left out when each extra one is
    // optional (`undefined` given for it); a result is dropped where the type returns `void`, and widened where
    // the type returns a union holding it (`() => string` given as `() => string | number`). The parameters both
    // have must be the same.
    static bool adaptableSignature(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                   mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults, bool &dropResult)
    {
        dropResult = false;
        // a type that failed to resolve (an error said already, `() => T[P]` indexed by a `string`) adapts nothing
        auto isNull = [](mlir::Type type) { return !type; };
        if (llvm::any_of(srcInputs, isNull) || llvm::any_of(destInputs, isNull) || llvm::any_of(srcResults, isNull)
            || llvm::any_of(destResults, isNull))
        {
            return false;
        }

        dropResult = !isVoidResults(srcResults) && isVoidResults(destResults);
        auto sameResults = srcResults == destResults || (isVoidResults(srcResults) && isVoidResults(destResults));
        // ...or none given as `any` (`() => print(x)` for `onFulfilled: (value: T) => R` of an R not inferred, GitHub
        // #1238): the adapter returns undefined, as the call of a function that returns nothing gives
        auto undefinedAsAny = isVoidResults(srcResults) && destResults.size() == 1
                              && isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::UndefinedType>(destResults.front());
        if (!sameResults && !dropResult && !undefinedAsAny
            && (isVoidResults(srcResults) || srcResults.size() != 1 || destResults.size() != 1
                || !resultWidensTo(srcResults.front(), destResults.front())))
        {
            return false;
        }

        // ...each the same, or an integer the caller gives where the function takes a number (`[1, 2].filter(pos)`
        // of a `pos(v: number)`: the literal's elements are s32), which the adapter converts (TSLANG 167), as it does an
        // `f64` or `f32`, a Float64Array's element (#2717)
        auto common = std::min(srcInputs.size(), destInputs.size());
        auto convertsInput = false;
        for (auto index = size_t(0); index < common; index++)
        {
            auto srcInput = srcInputs[index];
            auto destInput = destInputs[index];
            convertsInput = convertsInput || srcInput != destInput;
            // (and an `any` the caller gives where the function takes a type of its own - `(v: string) => string`
            // given as `(v: any) => string`, as TypeScript allows: the adapter casts it, checked at run time)
            // (and a value tuple the caller gives where the function takes an object type - `inventory.find(isCherries)` of an
            // untyped literal's elements and `isCherries(fruit: { name: string })`: the adapter makes it an object, object-literal
            // references)
            auto objectInput = dyn_cast<mlir_ts::ObjectType>(srcInput);
            auto boxesInput = objectInput && isa<mlir_ts::TupleType>(objectInput.getStorageType())
                              && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(destInput);
            // (and a value where the function takes one or `undefined` - `(max = 3) => ...` given as `(max: number) =>
            // void`: it is given it, #1506)
            if (srcInput != destInput && !isOptionalTaking(srcInput, destInput) && !MLIRTypeHelper::takesWiderType(srcInput, destInput)
                // (an array of lengths has them as `index`, #2802)
                && !(isa<mlir_ts::NumberType>(srcInput) && isa<mlir::IntegerType, mlir::IndexType, mlir::FloatType>(destInput))
                && !(isa<mlir::FloatType>(srcInput) && isa<mlir_ts::NumberType>(destInput))
                && !(isa<mlir_ts::AnyType, mlir_ts::UnknownType>(destInput) && !isa<mlir_ts::AnyType>(srcInput))
                && !boxesInput && !objectNumbersWiden(srcInput, destInput) && !enumOfNumbers(srcInput, destInput)
                && !shapesOfSameFields(srcInput, destInput) && !textOfOptionalText(srcInput, destInput))
            {
                return false;
            }
        }

        for (auto extra : srcInputs.drop_front(common))
        {
            if (!takesUndefined(extra))
            {
                return false;
            }
        }

        return convertsInput || !(sameResults && srcInputs.size() == destInputs.size());
    }

    // What a function type's rest parameter is, an array (`(...args: A) => T` with A `number[]`) or a tuple (A
    // `[number, string]`), null where it has none
    static mlir::Type restArrayOf(mlir_ts::FunctionType funcType)
    {
        if (!funcType || !funcType.isVarArg() || funcType.isCVarArg() || funcType.getNumInputs() == 0)
        {
            return mlir::Type();
        }

        auto rest = funcType.getInputs().back();
        return isa<mlir_ts::ArrayType, mlir_ts::TupleType>(rest) ? rest : mlir::Type();
    }

    // the type of the rest parameter's element at `index`: the array's element, the tuple's field (null past its end)
    static mlir::Type restElementType(mlir::Type rest, size_t index)
    {
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(rest))
        {
            return arrayType.getElementType();
        }

        auto tupleType = cast<mlir_ts::TupleType>(rest);
        return index < tupleType.size() ? tupleType.getFieldInfo(index).type : mlir::Type();
    }

    // what an adapter gives the parameter `srcInput` from an element of the rest array: the element, or an optional
    // of it where the parameter is an optional of the same (expandRestArguments reads it only where it is there)
    static mlir::Type restArgumentType(mlir::Type rest, mlir::Type elementType, mlir::Type srcInput)
    {
        // (every parameter isOptionalTaking accepts: one read with no check is the memory past the array's end, #1508)
        // (and an optional of any type where the elements are `any`, cast at run time: `c?: number` of `(...r: any[])`)
        return isa<mlir_ts::ArrayType>(rest)
                   && (isOptionalTaking(srcInput, elementType)
                       || (isa<mlir_ts::AnyType>(elementType) && isa<mlir_ts::OptionalType>(srcInput)))
               ? srcInput : elementType;
    }

    // adaptableSignature for a function given as a type with a rest array or tuple (TSLANG 94, 184): the parameters
    // the function takes past the type's fixed ones are elements of it. With the same parameters as those elements
    // there is still an adapter to make: it reads them out of it. `fixedCount` is the number of fixed ones.
    static bool adaptableToRestArray(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                     mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults,
                                     mlir::Type restArray, bool &dropResult, size_t &fixedCount)
    {
        fixedCount = destInputs.size() - 1;
        SmallVector<mlir::Type> destExpanded(destInputs.drop_back());
        for (auto index = fixedCount; index < srcInputs.size(); index++)
        {
            auto elementType = restElementType(restArray, index - fixedCount);
            if (!elementType)
            {
                dropResult = false;
                return false;
            }

            // an optional parameter, or one with a default, takes an element of the array where there is one, and is
            // `undefined` past its end (restArgumentType, #1502)
            destExpanded.push_back(restArgumentType(restArray, elementType, srcInputs[index]));
        }

        if (adaptableSignature(srcInputs, srcResults, destExpanded, destResults, dropResult))
        {
            return true;
        }

        dropResult = false;
        // (a declared function that returns nothing has no result, where the type's is `void`)
        return llvm::equal(srcInputs, destExpanded)
            && (srcResults == destResults || (isVoidResults(srcResults) && isVoidResults(destResults)));
    }

    // adaptableSignature for a function with a rest parameter given as a type with fixed parameters only (`(...r: any[])
    // => ...` as `(a: string, b: number) => void`, #1530): the arguments past the function's fixed ones are elements of its
    // rest array or tuple `sourceRest`, which the adapter makes of them. `srcExpanded` is the parameters with one for each.
    // With the same parameters as the type's there is still an adapter to make.
    static bool adaptableFromRest(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                  mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults, mlir::Type sourceRest,
                                  bool &dropResult, SmallVectorImpl<mlir::Type> &srcExpanded)
    {
        dropResult = false;
        auto isNull = [](mlir::Type type) { return !type; };
        if (srcInputs.empty() || llvm::any_of(srcInputs, isNull) || llvm::any_of(destInputs, isNull))
        {
            return false;
        }

        auto fixedCount = srcInputs.size() - 1;
        srcExpanded.assign(srcInputs.begin(), srcInputs.end() - 1);
        // (a tuple has all its fields, given or not)
        auto tupleType = dyn_cast<mlir_ts::TupleType>(sourceRest);
        auto restCount = tupleType ? tupleType.size() : destInputs.size() > fixedCount ? destInputs.size() - fixedCount : 0;
        for (auto index = size_t(0); index < restCount; index++)
        {
            auto elementType = restElementType(sourceRest, index);
            if (!elementType)
            {
                return false;
            }

            srcExpanded.push_back(elementType);
        }

        if (adaptableSignature(srcExpanded, srcResults, destInputs, destResults, dropResult))
        {
            return true;
        }

        dropResult = false;
        return llvm::equal(srcExpanded, destInputs)
            && (srcResults == destResults || (isVoidResults(srcResults) && isVoidResults(destResults)));
    }

    // adaptableSignature for a function whose rest parameter is a tuple given as a type whose is an array (`(...a: [string,
    // number]) => void` as `(...a: any[]) => void`, a typed listener put with the others, #2745): the tuple is made of the
    // array's elements. `srcExpanded` is the parameters with one for each of the tuple's
    static bool adaptableTupleToRestArray(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                          mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults, mlir::Type sourceRest,
                                          mlir::Type restArray, bool &dropResult, size_t &fixedCount,
                                          SmallVectorImpl<mlir::Type> &srcExpanded)
    {
        srcExpanded.assign(srcInputs.begin(), srcInputs.end() - 1);
        for (auto &field : cast<mlir_ts::TupleType>(sourceRest).getFields())
        {
            srcExpanded.push_back(field.type);
        }

        return adaptableToRestArray(srcExpanded, srcResults, destInputs, destResults, restArray, dropResult, fixedCount);
    }

    // adaptableSignature for a function with a rest parameter given as a type with one, of the same arrays, and fewer
    // parameters before it (`(a, ...others) => ...` as `(...args: number[]) => number`, #1683): those the type has not are the
    // array's first elements, and the function's rest is a copy of the others
    static bool adaptableRestToRest(mlir::ArrayRef<mlir::Type> srcInputs, mlir::TypeRange srcResults,
                                    mlir::ArrayRef<mlir::Type> destInputs, mlir::TypeRange destResults,
                                    mlir::Type sourceRest, mlir::Type restArray, bool &dropResult, size_t &fixedCount)
    {
        dropResult = false;
        if (!sourceRest || !isa<mlir_ts::ArrayType>(sourceRest) || !isa<mlir_ts::ArrayType>(restArray))
        {
            return false;
        }

        // (or of arrays of other elements, `(...a: number[]) => number` as `(...a: any[]) => any`: the copy converts each, #2751)
        bool dropsNothing;
        if (sourceRest == restArray ? srcInputs.size() == destInputs.size()
                                    : !adaptableSignature(cast<mlir_ts::ArrayType>(sourceRest).getElementType(), {},
                                                          cast<mlir_ts::ArrayType>(restArray).getElementType(), {}, dropsNothing))
        {
            return false;
        }

        // ...and one with fewer parameters before it than the type has (`(...xs) => ...` as `(a: number, ...r: number[]) =>
        // number`, #2362): those are the first elements of its rest, before the type's own
        if (srcInputs.size() < destInputs.size())
        {
            fixedCount = destInputs.size() - 1;
            SmallVector<mlir::Type> srcExpanded;
            return adaptableFromRest(srcInputs, srcResults, destInputs.drop_back(), destResults, sourceRest, dropResult, srcExpanded);
        }

        return adaptableToRestArray(srcInputs.drop_back(), srcResults, destInputs, destResults, restArray, dropResult, fixedCount);
    }

    // The arguments an adapter gives a function from the type's fixed ones and its rest array or tuple `rest`: the
    // fixed ones, then an element of it for each parameter the function takes past them
    mlir::LogicalResult MLIRGenImpl::expandRestArguments(mlir::Location location, const GenContext &genContext,
                                          mlir::ValueRange fixedArgs, mlir::Value rest, mlir::Type restArray,
                                          size_t fixedCount, mlir::ArrayRef<mlir::Type> srcInputs,
                                          SmallVectorImpl<mlir::Value> &expandedArgs)
    {
        auto srcCount = srcInputs.size();
        for (auto index = size_t(0); index < std::min((size_t)fixedArgs.size(), fixedCount); index++)
        {
            expandedArgs.push_back(fixedArgs[index]);
        }

        for (auto index = fixedCount; index < srcCount; index++)
        {
            auto elementIndex = (int64_t)(index - fixedCount);
            auto elementType = restElementType(restArray, elementIndex);
            if (isa<mlir_ts::TupleType>(restArray))
            {
                expandedArgs.push_back(builder.create<mlir_ts::ExtractPropertyOp>(location, elementType, rest,
                                                                                  builder.getDenseI64ArrayAttr({elementIndex})));
                continue;
            }

            auto readElement = [&]() -> mlir::Value {
                auto position = builder.create<mlir_ts::ConstantOp>(location, mth.getStructIndexType(), builder.getI32IntegerAttr((int)elementIndex));
                auto elementRef = builder.create<mlir_ts::ElementRefOp>(location, mlir_ts::RefType::get(elementType), rest, position);
                return builder.create<mlir_ts::LoadOp>(location, elementType, elementRef);
            };

            auto argumentType = restArgumentType(restArray, elementType, srcInputs[index]);
            if (argumentType == elementType)
            {
                expandedArgs.push_back(readElement());
                continue;
            }

            // index < rest.length ? rest[index] : undefined
            auto length = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), rest);
            auto lastIndex = builder.create<mlir_ts::ConstantOp>(location, builder.getIndexType(), builder.getIndexAttr(elementIndex));
            auto isGiven = builder.create<mlir_ts::LogicalBinaryOp>(
                location, mlir_ts::BooleanType::get(builder.getContext()),
                builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), length, lastIndex);
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{argumentType}, isGiven, true);
            {
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                auto element = readElement();
                auto valueType = mlir::cast<mlir_ts::OptionalType>(argumentType).getElementType();
                if (element.getType() != valueType)
                {
                    // an integer for a `number`, an `any` for a type of its own
                    auto castResult = cast(location, valueType, element, genContext);
                    if (castResult.failed_or_no_value())
                    {
                        return mlir::failure();
                    }

                    element = V(castResult);
                }

                mlir::Value given = builder.create<mlir_ts::OptionalValueOp>(location, argumentType, element);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{given});
                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                mlir::Value missing = builder.create<mlir_ts::OptionalUndefOp>(location, argumentType);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{missing});
            }

            expandedArgs.push_back(ifOp.getResults().front());
        }

        return mlir::success();
    }

    // The body of an adapter adaptableSignature allowed: calls `callee` with `leading` (a closure's captures, a
    // method's `this`) and then `args` - as many as the callee takes, `undefined` for its optional ones past them -
    // and returns its result as `destResults` says: as it is, widened, or dropped (released). Fails where an
    // argument or the result can't be cast.
    // ...and the function's own rest parameter: a copy of what is left of the type's (adaptableRestToRest)
    mlir::LogicalResult MLIRGenImpl::passRestTail(mlir::Location location, mlir::Value rest, mlir::ArrayRef<mlir::Type> srcInputs,
                                                  size_t fixedCount, SmallVectorImpl<mlir::Value> &expandedArgs,
                                                  const GenContext &callerGenContext)
    {
        // the locals of the copy are the adapter's, not captures of the function it is made in
        GenContext genContext(callerGenContext);
        SmallVector<mlir::Value> ownedVars;
        genContext.clearScopeVars();
        genContext.ownedVars = &ownedVars;
        genContext.parentBlockContext = nullptr;
        genContext.passResult = nullptr;
        genContext.capturedVars = nullptr;
        genContext.funcOp = builder.getInsertionBlock()->getParentOp()->getParentOfType<mlir_ts::FuncOp>();
        if (!genContext.funcOp)
        {
            genContext.funcOp = dyn_cast<mlir_ts::FuncOp>(builder.getInsertionBlock()->getParentOp());
        }

        // (the type's own parameters the function takes in its rest: its first elements)
        auto srcFixed = srcInputs.size() - 1;
        SmallVector<mlir::Value> first;
        if (srcFixed < fixedCount)
        {
            first.append(expandedArgs.begin() + srcFixed, expandedArgs.end());
            expandedArgs.truncate(srcFixed);
        }

        auto tail = mlirGenArrayRestCopy(location, mlir::cast<mlir_ts::ArrayType>(srcInputs.back()), rest,
                                         srcFixed < fixedCount ? 0 : (int64_t)(srcFixed - fixedCount), genContext, first);
        EXIT_IF_FAILED_OR_NO_VALUE(tail)
        expandedArgs.push_back(V(tail));
        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::emitSignatureAdapterBody(mlir::Location location, mlir::Value callee,
                                                              mlir::ValueRange leading,
                                                              mlir::ArrayRef<mlir::Type> srcInputs,
                                                              mlir::TypeRange srcResults, mlir::ValueRange args,
                                                              mlir::TypeRange destResults, mlir::Value resultRef,
                                                              const GenContext &callerGenContext, mlir::Type sourceRest,
                                                              size_t restFrom)
    {
        // the adapter is a function of its own: a local a cast of an argument makes (the copy of an object given for
        // another layout, under -mm=own) is given back where the adapter ends, not by the function it is made in
        GenContext genContext(callerGenContext);
        SmallVector<mlir::Value> ownedVars;
        genContext.clearScopeVars();
        genContext.ownedVars = &ownedVars;
        genContext.parentBlockContext = nullptr;

        SmallVector<mlir::Value, 4> operands(leading.begin(), leading.end());
        for (auto [index, paramType] : llvm::enumerate(srcInputs))
        {
            mlir::Value argument;
            if (index < args.size())
            {
                argument = args[index];
            }
            else if (isa<mlir_ts::OptionalType>(paramType))
            {
                argument = builder.create<mlir_ts::OptionalUndefOp>(location, paramType);
            }
            else
            {
                argument = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
            }

            if (argument.getType() != paramType)
            {
                auto castResult = textOfOptionalText(paramType, argument.getType())
                    ? conditionalValue(location, builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), argument),
                        [&]() -> ValueOrLogicalResult {
                            return V(builder.create<mlir_ts::ValueOp>(location, paramType, argument));
                        },
                        [&](mlir::Type) -> ValueOrLogicalResult {
                            return V(builder.create<mlir_ts::ConstantOp>(location, paramType, builder.getStringAttr("")));
                        })
                    : cast(location, paramType, argument, genContext);
                if (castResult.failed_or_no_value())
                {
                    return mlir::failure();
                }

                argument = V(castResult);
            }

            operands.push_back(argument);
        }

        // the callee's own rest parameter: made of the arguments past its fixed ones, as a call makes it (adaptableFromRest)
        if (sourceRest)
        {
            auto firstRest = leading.size() + restFrom;
            SmallVector<mlir::Value> elements(operands.begin() + firstRest, operands.end());
            operands.truncate(firstRest);
            if (isa<mlir_ts::TupleType>(sourceRest))
            {
                operands.push_back(builder.create<mlir_ts::CreateTupleOp>(location, sourceRest, elements));
            }
            else
            {
                mlirGenRetainCaptured(location, elements);
                operands.push_back(builder.create<mlir_ts::CreateArrayOp>(location, sourceRest, elements));
            }
        }

        auto callOp = builder.create<mlir_ts::CallIndirectOp>(location, callee, operands);
        auto dropResult = !isVoidResults(srcResults) && isVoidResults(destResults);
        auto ownsResult = !isVoidResults(srcResults) && mth.ownsHeapMemory(location, srcResults.front());
        if (resultRef)
        {
            // handed on as `return f(x)` hands it: owned, and taken over by the return (a string `map` builds came
            // back as a second reference). Widened, as `function h(): string | number { return s(); }` is: the
            // union retained for the return, the call's own reference a temporary given back - a return of a
            // cast of a taken-over result is not one OwnedReturnConsumptionPass reads as returning owned, and
            // one such function in a module leaves every call through a function value there unreleased
            // (a function that returns nothing, given as one that returns `any`: undefined, adaptableSignature)
            mlir::Value result = isVoidResults(srcResults)
                                     ? mlir::Value(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()))
                                     : callOp.getResult(0);

            // a function that never returns: the adapter's return is never reached, and has no value of it to give
            if (isa<mlir_ts::NeverType>(result.getType()))
            {
                auto nothing = builder.create<mlir_ts::DefaultOp>(location, destResults.front());
                builder.create<mlir_ts::ReturnValOp>(location, nothing, resultRef);
                return mlir::success();
            }

            auto widened = result.getType() != destResults.front();
            if (ownsResult)
            {
                callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                if (!widened)
                {
                    callOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                }
            }

            if (widened)
            {
                auto castResult = cast(location, destResults.front(), result, genContext);
                if (castResult.failed_or_no_value())
                {
                    return mlir::failure();
                }

                result = V(castResult);
                if (mth.ownsHeapMemory(location, result.getType()))
                {
                    builder.create<mlir_ts::RetainOp>(location, result);
                }
            }

            releaseScopeOwnedVars(location, ownedVars);
            builder.create<mlir_ts::ReturnValOp>(location, result, resultRef);
            return mlir::success();
        }

        if (dropResult && ownsResult)
        {
            // dropped as a call statement drops it: an owned temporary nothing takes, released
            callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        releaseScopeOwnedVars(location, ownedVars);
        return mlir::success();
    }

    // A named function, or an arrow, given as a function type it does not match exactly but can be adapted to
    // (adaptableSignature: fewer parameters - `apply(one)` where `apply` takes `(a: number, b: number) => number` and
    // `one` takes `a` only -, more optional ones, a result dropped or widened). It is given as a function of its own
    // that takes what the type says and calls it as it expects - called with every argument the type says, it
    // would read them where it does not expect them. An arrow that captures is the same, bound over its captures:
    // the function of its own takes the captures first, as the arrow does, and the closure is bound to it instead.
    // Null where it is not that (a bound method, a function value read at run time: functionValueAdapter).
    mlir::Value MLIRGenImpl::fewerParametersThunk(mlir::Location location, mlir::Value value, mlir::Type type,
                                                  const GenContext &genContext)
    {
        // a field of a constant object (`const t = { produce: () => 45 }` folds to a constant of the functions'
        // names) is that function, named (TSLANG 208): read as a value, it would be boxed (functionValueAdapter),
        // which -mm=own takes for a second reference of the box where the object holding it is stored
        if (auto extractOp = value.getDefiningOp<mlir_ts::ExtractPropertyOp>(); extractOp && extractOp.getPosition().size() == 1)
        {
            if (auto constantOp = extractOp.getObject().getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto elements = dyn_cast<mlir::ArrayAttr>(constantOp.getValue());
                auto position = extractOp.getPosition().front();
                auto symbol = elements && position >= 0 && position < (int64_t)elements.size()
                    ? dyn_cast<mlir::FlatSymbolRefAttr>(elements[position])
                    : mlir::FlatSymbolRefAttr();
                if (symbol && isa<mlir_ts::FunctionType>(value.getType()))
                {
                    auto symbolValue = builder.create<mlir_ts::SymbolRefOp>(location, value.getType(), symbol);
                    if (auto thunk = fewerParametersThunk(location, symbolValue, type, genContext))
                    {
                        return thunk;
                    }

                    symbolValue->erase();
                    return mlir::Value();
                }
            }

            // ...and of an object made here of named functions: a class given as an interface of a construct
            // signature (`const c: Constructor<Plain> = Plain`) is the object `{ .new_ctor: <the function made for
            // the class> }`, which the interface's `new (...args: any[])` reads through an adapter
            if (auto createTupleOp = extractOp.getObject().getDefiningOp<mlir_ts::CreateTupleOp>())
            {
                auto position = extractOp.getPosition().front();
                auto items = createTupleOp.getItems();
                auto item = position >= 0 && position < (int64_t)items.size() ? items[position] : mlir::Value();
                auto itemSymbolRefOp = item ? item.getDefiningOp<mlir_ts::SymbolRefOp>() : mlir_ts::SymbolRefOp();
                if (itemSymbolRefOp && isa<mlir_ts::FunctionType>(value.getType()) && item.getType() == value.getType())
                {
                    auto symbolValue = builder.create<mlir_ts::SymbolRefOp>(location, value.getType(),
                                                                            itemSymbolRefOp.getIdentifierAttr());
                    if (auto thunk = fewerParametersThunk(location, symbolValue, type, genContext))
                    {
                        return thunk;
                    }

                    symbolValue->erase();
                    return mlir::Value();
                }
            }
        }

        auto boundOp = value.getDefiningOp<mlir_ts::CreateBoundFunctionOp>();
        auto symbolRefOp = boundOp ? boundOp.getFunc().getDefiningOp<mlir_ts::SymbolRefOp>()
                                   : value.getDefiningOp<mlir_ts::SymbolRefOp>();
        auto inFuncType = symbolRefOp ? dyn_cast<mlir_ts::FunctionType>(symbolRefOp.getType()) : mlir_ts::FunctionType();
        auto resFuncType = mth.GetFunctionType(type);
        // a closure's own value is its function bound over the captures (a method's is bound to its object)
        auto closure = boundOp && boundOp->hasAttr(OWNS_CAPTURE_ATTR_NAME);
        // ...or one with a rest parameter, whose array holds what the function takes after the others (`(...args: A)
        // => T` with A an array, given `(n: number) => number`, TSLANG 94): the adapter reads them out of it
        auto restArray = restArrayOf(resFuncType);
        // ...or given by a function with a rest parameter of its own, which the adapter makes (#1530)
        auto sourceRest = restArrayOf(inFuncType);
        auto tupleToRest = sourceRest && restArray && isa<mlir_ts::TupleType>(sourceRest) && isa<mlir_ts::ArrayType>(restArray);
        auto restToRest = sourceRest && restArray && !tupleToRest;
        if (!symbolRefOp || !inFuncType || !resFuncType || (inFuncType.isVarArg() && !sourceRest)
            || inFuncType.isCVarArg() || (resFuncType.isVarArg() && !restArray) || resFuncType.isCVarArg()
            || (boundOp && (!closure || inFuncType.getInputs().empty())))
        {
            return mlir::Value();
        }

        // a bound function type's own `this` is no parameter a caller gives
        mlir::ArrayRef<mlir::Type> destInputs = resFuncType.getInputs();
        if (isa<mlir_ts::BoundFunctionType>(type) && !destInputs.empty())
        {
            destInputs = destInputs.drop_front();
        }

        auto inInputs = inFuncType.getInputs();
        auto srcInputs = boundOp ? inInputs.drop_front() : inInputs;

        bool dropResult;
        size_t fixedCount = destInputs.size();
        SmallVector<mlir::Type> srcExpanded;
        auto restFrom = srcInputs.empty() ? size_t(0) : srcInputs.size() - 1;
        auto adaptable = tupleToRest
            ? adaptableTupleToRestArray(srcInputs, inFuncType.getResults(), destInputs, resFuncType.getResults(), sourceRest,
                                        restArray, dropResult, fixedCount, srcExpanded)
            : restToRest
            ? adaptableRestToRest(srcInputs, inFuncType.getResults(), destInputs, resFuncType.getResults(), sourceRest, restArray,
                                  dropResult, fixedCount)
            : sourceRest
            ? adaptableFromRest(srcInputs, inFuncType.getResults(), destInputs, resFuncType.getResults(), sourceRest, dropResult,
                                srcExpanded)
            : restArray
            ? adaptableToRestArray(srcInputs, inFuncType.getResults(), destInputs, resFuncType.getResults(), restArray,
                                   dropResult, fixedCount)
            : adaptableSignature(srcInputs, inFuncType.getResults(), destInputs, resFuncType.getResults(), dropResult);
        if (!adaptable)
        {
            return mlir::Value();
        }

        if (restToRest)
        {
            // (the rest array is passed on as a parameter, not made of arguments)
            sourceRest = {};
        }
        else if (sourceRest)
        {
            srcInputs = srcExpanded;
        }

        SmallVector<mlir::Type> resInputs;
        if (boundOp)
        {
            resInputs.push_back(inInputs.front());
        }

        resInputs.append(destInputs.begin(), destInputs.end());

        auto calleeName = symbolRefOp.getIdentifier();
        auto thunkType = mlir_ts::FunctionType::get(builder.getContext(), resInputs, resFuncType.getResults(), !!restArray);
        // one for each type it is given as: the name is the type's, printed (deterministic, unlike its pointer)
        std::string typeText;
        llvm::raw_string_ostream typeStream(typeText);
        typeStream << thunkType;
        auto thunkName = (calleeName + ".adapt." + llvm::utohexstr(llvm::xxh3_64bits(typeText))).str();
        // (its `length` is the function's own, #2304)
        if (auto found = functionLengths.find(calleeName); found != functionLengths.end())
        {
            auto calleeLength = found->second;
            functionLengths[thunkName] = calleeLength;
        }
        if (!lookupModuleSymbol(thunkName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);

            // compiler glue with no source to step through, as INSTANCEOF_NONE_NAME's; without --di it
            // carries the place it is made for, so an error found in it (an own rule) points there
            mlir::Location noLocation = compileOptions.generateDebugInfo
                ? mlir::Location(mlir::UnknownLoc::get(builder.getContext()))
                : stripMetadata(location);
            auto funcOp = mlir_ts::FuncOp::create(noLocation, thunkName, thunkType);
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());
            funcOp->setAttr(ADAPTER_OF_ATTR_NAME, builder.getStringAttr(calleeName));

            // ...but with --di a function of its own to the debugger, as the catch copy thunk is
            // (mlirGenCatchCopyThunk): its call into the callee needs a location, or LLVM rejects the
            // module ("inlinable function call in a function with a DISubprogram location must have a
            // debug location"). A subprogram for the thunk at the place that first needs it, the body
            // scoped under it.
            DITableScopeT debugFuncScope(debugScope);
            if (compileOptions.generateDebugInfo)
            {
                MLIRDebugInfoHelper mdi(builder, debugScope);
                auto plainLocation = stripMetadata(location);
                funcOp->setLoc(mdi.getSubprogram(plainLocation, thunkName, thunkName, plainLocation, /*glue=*/true));
                noLocation = locFuseWithScope(plainLocation);
            }

            // (a loop one of the casts makes is of the adapter, not of the function it is made in: `(p: number[]) => void` as
            // `(p: any) => void` in a generic function, #2747)
            GenContext adapterGenContext(genContext);
            adapterGenContext.funcOp = funcOp;
            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);

            auto destResults = resFuncType.getResults();
            auto hasResult = !isVoidResults(destResults);
            auto entryOp = builder.create<mlir_ts::EntryOp>(
                noLocation, hasResult ? mlir::Type(mlir_ts::RefType::get(destResults.front())) : mlir::Type());

            auto callee = builder.create<mlir_ts::SymbolRefOp>(noLocation, inFuncType,
                                                               mlir::FlatSymbolRefAttr::get(builder.getContext(), calleeName));
            // what it passes on goes through its parameters, as any function's does: -mm=own reads a
            // parameter given to a callee that keeps it as one this function keeps (its callers then
            // give it, or a copy of a string they lend), where a bare argument is given without being owned
            SmallVector<mlir::Value> passed;
            auto passedCount = restToRest ? entryBlock.getNumArguments()
                                          : std::min(entryBlock.getNumArguments(), (unsigned)srcInputs.size() + (boundOp ? 1u : 0u));
            for (auto [index, argument] : llvm::enumerate(entryBlock.getArguments().take_front(passedCount)))
            {
                auto paramOp = builder.create<mlir_ts::ParamOp>(noLocation, mlir_ts::RefType::get(argument.getType()), argument,
                                                                builder.getBoolAttr(false), builder.getIndexAttr(index + 1));
                passed.push_back(builder.create<mlir_ts::LoadOp>(noLocation, argument.getType(), paramOp));
            }

            mlir::ValueRange leading = boundOp ? mlir::ValueRange(passed).take_front(1) : mlir::ValueRange();
            mlir::ValueRange args = boundOp ? mlir::ValueRange(passed).drop_front(1) : mlir::ValueRange(passed);

            // the rest array's elements, for the parameters past the others
            SmallVector<mlir::Value> expandedArgs;
            if (restArray)
            {
                auto restIndex = (boundOp ? 1u : 0u) + (unsigned)fixedCount;
                mlir::Value rest;
                if (restIndex < passed.size())
                {
                    rest = passed[restIndex];
                }
                else
                {
                    auto restParam = builder.create<mlir_ts::ParamOp>(
                        noLocation, mlir_ts::RefType::get(restArray), entryBlock.getArgument(restIndex),
                        builder.getBoolAttr(false), builder.getIndexAttr(restIndex + 1));
                    rest = builder.create<mlir_ts::LoadOp>(noLocation, restArray, restParam);
                }

                if (mlir::failed(expandRestArguments(noLocation, adapterGenContext, args, rest, restArray, fixedCount,
                                                     restToRest ? srcInputs.drop_back() : srcInputs, expandedArgs))
                    || (restToRest && mlir::failed(passRestTail(noLocation, rest, srcInputs, fixedCount, expandedArgs, adapterGenContext))))
                {
                    eraseGeneratedFunction(funcOp);
                    return mlir::Value();
                }

                args = mlir::ValueRange(expandedArgs);
            }
            if (mlir::failed(emitSignatureAdapterBody(noLocation, callee, leading, srcInputs, inFuncType.getResults(),
                                                      args, destResults,
                                                      hasResult ? entryOp.getReference() : mlir::Value(), adapterGenContext,
                                                      sourceRest, restFrom)))
            {
                eraseGeneratedFunction(funcOp);
                return mlir::Value();
            }

            builder.create<mlir_ts::ExitOp>(noLocation, hasResult ? entryOp.getReference() : mlir::Value());

            // a dummy run (a type being evaluated) keeps none of the functions it makes, the callee among them:
            // an adapter kept from it named a function no module had (`const f = (a: number[]) => a.some((k) =>
            // k > 2)` at module level, GitHub #1144 item 4). The run that keeps its IR makes it again.
            if (genContext.dummyRun)
            {
                eraseGeneratedFunction(funcOp);
            }
            else
            {
                pushFunction(funcOp);
            }
        }

        if (boundOp)
        {
            // while only a type is asked for (evaluate), a closure of the function being made stays as it is: the adapter goes
            // with the scratch module, and the closure was left bound to a function no module had (`await Promise.all(
            // xs.map(run))` of a local `run` that captures)
            auto *insertionBlock = builder.getInsertionBlock();
            auto *insertionOp = insertionBlock ? insertionBlock->getParentOp() : nullptr;
            auto makingFuncOp = insertionOp && !isa<mlir_ts::FuncOp>(insertionOp)
                ? insertionOp->getParentOfType<mlir_ts::FuncOp>() : dyn_cast_or_null<mlir_ts::FuncOp>(insertionOp);
            auto onlyEvaluated = makingFuncOp && makingFuncOp == tempFuncOp
                && boundOp->getParentOfType<mlir_ts::FuncOp>() != makingFuncOp;
            // ...and so does one with a name, `const run = () => ...`, which may be called or given as another type after this
            // (`xs.map(run); g(run)`: g was given the function made for map). Under -mm=own its captures have one owner: a cast
            auto isNamed = boundOp->hasAttr(NAMED_CLOSURE_ATTR_NAME);
            if (isNamed && !onlyEvaluated && compileOptions.memoryModel == MemoryModelOwn)
            {
                auto adapted = builder.create<mlir_ts::CastOp>(
                    location, mlir_ts::BoundFunctionType::get(builder.getContext(), thunkType), boundOp.getResult());
                adapted->setAttr(CLOSURE_ADAPTER_ATTR_NAME, mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
                return adapted.getResult();
            }

            if (onlyEvaluated || isNamed)
            {
                auto thunkRef = builder.create<mlir_ts::SymbolRefOp>(
                    location, thunkType, mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
                auto adaptedOp = builder.create<mlir_ts::CreateBoundFunctionOp>(
                    location, mlir_ts::BoundFunctionType::get(builder.getContext(), thunkType), boundOp.getThisVal(), thunkRef);
                adaptedOp->setAttr(ADAPTED_CLOSURE_ATTR_NAME, builder.getUnitAttr());
                return adaptedOp.getResult();
            }

            // the closure itself is bound to it, keeping what owns its captures (its retain and release)
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPoint(boundOp);
            auto thunkRef = builder.create<mlir_ts::SymbolRefOp>(
                location, thunkType, mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
            boundOp.getFuncMutable().assign(thunkRef);
            boundOp.getResult().setType(mlir_ts::BoundFunctionType::get(builder.getContext(), thunkType));
            return boundOp.getResult();
        }

        return builder.create<mlir_ts::SymbolRefOp>(location, thunkType,
                                                    mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
    }

    // A function value known at run time only - a parameter, a variable, a bound method read off an object
    // (`val.something`) - given as a function type it can be adapted to (adaptableSignature): there is no function
    // of its own to name, so it goes into a box, as a closure's captures do, and an adapter bound to the box calls
    // it (the box and the adapter are again two words, as a bound function's `this` and its function are). Under
    // -mm=own too (TSLANG 188): a function that owns nothing is boxed as it is, and a closure - whose captures the box
    // would hold a second reference to - is refused by the own rules where it is boxed. Null where it is not that.
    mlir::Value MLIRGenImpl::functionValueAdapter(mlir::Location location, mlir::Value value, mlir::Type type,
                                                  const GenContext &genContext)
    {
        auto valueType = value.getType();
        if (valueType == type
            || !isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(valueType)
            || !isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type))
        {
            return mlir::Value();
        }

        auto srcType = mth.GetFunctionType(valueType);
        auto destType = mth.GetFunctionType(type);
        // a type whose rest parameter is an array the function's parameters are read out of (TSLANG 94)
        auto restArray = restArrayOf(destType);
        // a function with a rest parameter of its own, which the adapter makes (#1530)
        auto sourceRest = restArrayOf(srcType);
        // ...and one given as a type with the same rest parameter, its result not wanted (`f as (...a: any[]) => void` of a
        // `Function`): the array is passed on as it is (#1652)
        // (a closure's captures come before its parameters: `(...a: V[]) => a.length + k` as a `(...a: V[]) => V`, #3051)
        auto sourceInputs = srcType ? srcType.getInputs() : mlir::ArrayRef<mlir::Type>();
        if (isa<mlir_ts::BoundFunctionType>(valueType) && !sourceInputs.empty())
        {
            sourceInputs = sourceInputs.drop_front();
        }

        auto sameRest = sourceRest && restArray && sourceInputs == destType.getInputs() && isa<mlir_ts::HybridFunctionType>(type);
        if (sameRest)
        {
            sourceRest = {};
            restArray = {};
        }

        auto tupleToRest = sourceRest && restArray && isa<mlir_ts::TupleType>(sourceRest) && isa<mlir_ts::ArrayType>(restArray);
        auto restToRest = sourceRest && restArray && !tupleToRest;
        if (!srcType || !destType || (!sameRest && srcType.isVarArg() && !sourceRest) || srcType.isCVarArg()
            || (!sameRest && destType.isVarArg() && !restArray)
            || destType.isCVarArg())
        {
            return mlir::Value();
        }

        // a bound method's `this`, and a bound function type's, is no parameter a caller gives: the box takes the
        // type's place, as its `this`
        auto isBound = isa<mlir_ts::BoundFunctionType>(valueType);
        mlir::ArrayRef<mlir::Type> srcInputs = srcType.getInputs();
        if (isBound)
        {
            if (srcInputs.empty())
            {
                return mlir::Value();
            }

            srcInputs = srcInputs.drop_front();
        }

        mlir::ArrayRef<mlir::Type> destInputs = destType.getInputs();
        if (isa<mlir_ts::BoundFunctionType>(type) && !destInputs.empty())
        {
            destInputs = destInputs.drop_front();
        }

        bool dropResult;
        size_t fixedCount = destInputs.size();
        SmallVector<mlir::Type> srcExpanded;
        auto restFrom = srcInputs.empty() ? size_t(0) : srcInputs.size() - 1;
        if (!(tupleToRest ? adaptableTupleToRestArray(srcInputs, srcType.getResults(), destInputs, destType.getResults(), sourceRest,
                                                      restArray, dropResult, fixedCount, srcExpanded)
              : restToRest ? adaptableRestToRest(srcInputs, srcType.getResults(), destInputs, destType.getResults(), sourceRest,
                                               restArray, dropResult, fixedCount)
              : sourceRest ? adaptableFromRest(srcInputs, srcType.getResults(), destInputs, destType.getResults(), sourceRest,
                                             dropResult, srcExpanded)
              : restArray ? adaptableToRestArray(srcInputs, srcType.getResults(), destInputs, destType.getResults(), restArray,
                                               dropResult, fixedCount)
                        : adaptableSignature(srcInputs, srcType.getResults(), destInputs, destType.getResults(), dropResult)))
        {
            return mlir::Value();
        }

        auto sourceLength = functionLengthOf(srcInputs, srcType.isVarArg());
        if (restToRest)
        {
            sourceRest = {};
        }
        else if (sourceRest)
        {
            srcInputs = srcExpanded;
        }

        // the function value itself: a bound method keeps its receiver as every memory model expects one to
        // (under rc a reference to it, with the receiver's own type tag)
        SmallVector<mlir_ts::FieldInfo> fields{
            {MLIRHelper::TupleFieldName("func", builder.getContext()), valueType, false, mlir_ts::AccessLevel::Public}};
        auto boxStorageType = mlir_ts::TupleType::get(builder.getContext(), fields);
        auto boxType = mlir_ts::RefType::get(boxStorageType);

        SmallVector<mlir::Type> thunkInputs{boxType};
        thunkInputs.append(destInputs.begin(), destInputs.end());
        auto thunkType = mlir_ts::FunctionType::get(builder.getContext(), thunkInputs, destType.getResults(), !!restArray || sameRest);

        // one adapter for each pair of types: the name is the types', printed (deterministic, unlike their pointers)
        std::string typesText;
        llvm::raw_string_ostream typesStream(typesText);
        typesStream << valueType << "|" << thunkType;
        auto thunkName = (sourceRest ? ".value_adapter.rest." : ".value_adapter.") + llvm::utohexstr(llvm::xxh3_64bits(typesText));
        // (its `length`: which function it holds is not known, but what its type takes is)
        functionLengths[thunkName] = sourceLength;
        if (!lookupModuleSymbol(thunkName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);

            // without --di it carries the place it is made for, so an error found in it (an own rule: a closure's
            // captures, which the box holds a second reference to) points there, not to `<unknown>`
            mlir::Location noLocation = compileOptions.generateDebugInfo
                ? mlir::Location(mlir::UnknownLoc::get(builder.getContext()))
                : stripMetadata(location);
            auto funcOp = mlir_ts::FuncOp::create(noLocation, thunkName, thunkType);
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());
            funcOp->setAttr(ADAPTER_OF_ATTR_NAME, mlir::TypeAttr::get(valueType));

            // with --di a subprogram of its own at the file's place, as virtualSlotAdapterThunk's
            DITableScopeT debugFuncScope(debugScope);
            auto fileLoc = location->findInstanceOf<mlir::FileLineColLoc>();
            if (!fileLoc)
            {
                fileLoc = mlir::FileLineColLoc::get(builder.getStringAttr(mainSourceFileName), 1, 1);
            }

            if (compileOptions.generateDebugInfo && fileLoc)
            {
                MLIRDebugInfoHelper mdi(builder, debugScope);
                mlir::Location plainLocation = fileLoc;
                funcOp->setLoc(mdi.getSubprogram(plainLocation, thunkName, thunkName, plainLocation, /*glue=*/true));
                noLocation = locFuseWithScope(plainLocation);
            }

            // (a loop one of the casts makes is of the adapter, not of the function it is made in: `(p: number[]) => void` as
            // `(p: any) => void` in a generic function, #2747)
            GenContext adapterGenContext(genContext);
            adapterGenContext.funcOp = funcOp;
            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);

            auto destResults = destType.getResults();
            auto hasResult = !isVoidResults(destResults);
            auto entryOp = builder.create<mlir_ts::EntryOp>(
                noLocation, hasResult ? mlir::Type(mlir_ts::RefType::get(destResults.front())) : mlir::Type());

            auto box = entryBlock.getArgument(0);
            auto funcRef = builder.create<mlir_ts::PropertyRefOp>(noLocation, mlir_ts::RefType::get(valueType), box,
                                                                  builder.getI32IntegerAttr(0));
            mlir::Value func = builder.create<mlir_ts::LoadOp>(noLocation, valueType, funcRef);
            SmallVector<mlir::Value, 1> leading;
            mlir::Value callee = func;
            if (isBound)
            {
                leading.push_back(builder.create<mlir_ts::GetThisOp>(noLocation, srcType.getInput(0), func));
                callee = builder.create<mlir_ts::GetMethodOp>(noLocation, srcType, func);
            }

            mlir::ValueRange args = entryBlock.getArguments().drop_front();
            SmallVector<mlir::Value> expandedArgs;
            if (restArray)
            {
                if (mlir::failed(expandRestArguments(noLocation, adapterGenContext, args, args.back(), restArray, fixedCount,
                                                     restToRest ? srcInputs.drop_back() : srcInputs, expandedArgs))
                    || (restToRest && mlir::failed(passRestTail(noLocation, args.back(), srcInputs, fixedCount, expandedArgs, adapterGenContext))))
                {
                    eraseGeneratedFunction(funcOp);
                    return mlir::Value();
                }

                args = mlir::ValueRange(expandedArgs);
            }

            if (mlir::failed(emitSignatureAdapterBody(noLocation, callee, leading, srcInputs, srcType.getResults(),
                                                      args, destResults,
                                                      hasResult ? entryOp.getReference() : mlir::Value(), adapterGenContext,
                                                      sourceRest, restFrom)))
            {
                eraseGeneratedFunction(funcOp);
                return mlir::Value();
            }

            builder.create<mlir_ts::ExitOp>(noLocation, hasResult ? entryOp.getReference() : mlir::Value());

            // (kept from a dummy run, it called a helper no module had, as fewerParametersThunk's: `return f as (a: any) =>
            // void` of a generic function, and its `.any_string`, #2747)
            if (genContext.dummyRun)
            {
                eraseGeneratedFunction(funcOp);
            }
            else
            {
                pushFunction(funcOp);
            }
        }

        // the box is the adapter's own, as a closure's capture box is (resolveFunctionWithCapture): it holds a
        // reference to the function value of its own, released with the box
        mlirGenRetainCaptured(location, mlir::ValueRange{value});
        auto boxValue = builder.create<mlir_ts::CaptureOp>(location, boxType, mlir::ValueRange{value});
        auto thunkRef = builder.create<mlir_ts::SymbolRefOp>(location, thunkType,
                                                             mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
        auto boundFuncVal = builder.create<mlir_ts::CreateBoundFunctionOp>(location, getBoundFunctionType(thunkType),
                                                                           boxValue, thunkRef);
        boundFuncVal->setAttr(OWNS_CAPTURE_ATTR_NAME, builder.getUnitAttr());
        builder.create<mlir_ts::RetainOp>(location, boundFuncVal);
        boundFuncVal->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        return boundFuncVal;
    }

    // A bound method given as a function type that takes more parameters than the method does, the extra ones
    // first: `call_func(user.sayHi, user)` where `call_func` takes `(o: object) => void` (an object parameter
    // first is taken as a `this` when the types are matched). The function value is called with its `this` and
    // every argument the type says - `sayHi(user, user)` - which natively the method got away with, and which
    // wasm's call_indirect checks against the signature and traps on. What the method's `this` is, and the method
    // itself, are known only at run time (read from a field, `user.sayHi`), so the adapter cannot name it: the
    // bound method goes into a box, as a closure's captures do - the box and the adapter bound to it are again two
    // words, as a bound method's `this` and its function are - and the adapter calls the method with its `this`
    // and the last arguments, as many as the method takes (the first ones: functionValueAdapter). Null where it is
    // not that.
    mlir::Value MLIRGenImpl::boundMethodWiderTypeAdapter(mlir::Location location, mlir::Value value, mlir::Type type,
                                                         const GenContext &genContext)
    {
        // -mm=own does not take a bound method given as a function value yet ("takes a second reference"), and
        // says so where it is given; an adapter would only add an error of its own, without a place in the source
        // (a value already of the type takes no more parameters: a closure returned as its own type,
        // `function f(n) { return m => m + n; }`, was wrapped and its captures read as the box)
        auto boundType = dyn_cast<mlir_ts::BoundFunctionType>(value.getType());
        if (compileOptions.memoryModel == MemoryModelOwn || !boundType || value.getType() == type
            || !isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type))
        {
            return mlir::Value();
        }

        auto methodType = mth.GetFunctionType(boundType);
        auto destType = mth.GetFunctionType(type);
        if (!methodType || !destType || methodType.getNumInputs() == 0 || methodType.isVarArg() || methodType.isCVarArg()
            || destType.isVarArg() || destType.isCVarArg())
        {
            return mlir::Value();
        }

        // a bound method type to give it as (`o.f` of `{ f?(b?: string): void }`) has a `this` of its own first:
        // the box takes its place, as the bound method's `this` (a call passes the box there, then the arguments)
        mlir::ArrayRef<mlir::Type> destInputs = destType.getInputs();
        if (isa<mlir_ts::BoundFunctionType>(type) && !destInputs.empty())
        {
            destInputs = destInputs.drop_front();
        }

        auto isVoid = [](mlir::TypeRange results) {
            return results.empty() || (results.size() == 1 && isa<mlir_ts::VoidType>(results.front()));
        };

        // the method's own parameters, after its `this`, are the type's last ones
        auto ownParams = methodType.getNumInputs() - 1;
        if (destInputs.size() <= ownParams)
        {
            return mlir::Value();
        }

        if (!(methodType.getResults() == destType.getResults()
              || (isVoid(methodType.getResults()) && isVoid(destType.getResults()))))
        {
            return mlir::Value();
        }

        auto thisType = methodType.getInput(0);
        // the bound method itself, its `this` and its function: a bound method keeps its receiver as every
        // memory model expects one to (under rc a reference to it, with the receiver's own type tag)
        SmallVector<mlir_ts::FieldInfo> fields{
            {MLIRHelper::TupleFieldName("method", builder.getContext()), boundType, false, mlir_ts::AccessLevel::Public}};
        auto boxStorageType = mlir_ts::TupleType::get(builder.getContext(), fields);
        auto boxType = mlir_ts::RefType::get(boxStorageType);

        SmallVector<mlir::Type> thunkInputs{boxType};
        thunkInputs.append(destInputs.begin(), destInputs.end());
        auto thunkType = mlir_ts::FunctionType::get(builder.getContext(), thunkInputs, destType.getResults(), false);

        // one adapter for each pair of types: the name is the types', printed (deterministic, unlike their pointers)
        std::string typesText;
        llvm::raw_string_ostream typesStream(typesText);
        typesStream << methodType << "|" << thunkType;
        auto thunkName = ".bound_adapter." + llvm::utohexstr(llvm::xxh3_64bits(typesText));
        if (!lookupModuleSymbol(thunkName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);

            mlir::Location noLocation = mlir::UnknownLoc::get(builder.getContext());
            auto funcOp = mlir_ts::FuncOp::create(noLocation, thunkName, thunkType);
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());
            funcOp->setAttr(ADAPTER_OF_ATTR_NAME, mlir::TypeAttr::get(boundType));

            // with --di a subprogram of its own at the file's place, as virtualSlotAdapterThunk's
            DITableScopeT debugFuncScope(debugScope);
            auto fileLoc = location->findInstanceOf<mlir::FileLineColLoc>();
            if (!fileLoc)
            {
                fileLoc = mlir::FileLineColLoc::get(builder.getStringAttr(mainSourceFileName), 1, 1);
            }

            if (compileOptions.generateDebugInfo && fileLoc)
            {
                MLIRDebugInfoHelper mdi(builder, debugScope);
                mlir::Location plainLocation = fileLoc;
                funcOp->setLoc(mdi.getSubprogram(plainLocation, thunkName, thunkName, plainLocation, /*glue=*/true));
                noLocation = locFuseWithScope(plainLocation);
            }

            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);

            auto results = methodType.getResults();
            auto hasResult = !results.empty() && !isa<mlir_ts::VoidType>(results.front());
            auto entryOp = builder.create<mlir_ts::EntryOp>(
                noLocation, hasResult ? mlir::Type(mlir_ts::RefType::get(results.front())) : mlir::Type());

            auto box = entryBlock.getArgument(0);
            auto boundRef = builder.create<mlir_ts::PropertyRefOp>(noLocation, mlir_ts::RefType::get(boundType), box,
                                                                   builder.getI32IntegerAttr(0));
            auto bound = builder.create<mlir_ts::LoadOp>(noLocation, boundType, boundRef);
            SmallVector<mlir::Value, 4> operands{builder.create<mlir_ts::GetThisOp>(noLocation, thisType, bound)};
            // after the box: the last arguments
            auto firstOwn = entryBlock.getNumArguments() - ownParams;
            for (auto index = 0u; index < ownParams; index++)
            {
                mlir::Value argument = entryBlock.getArgument(firstOwn + index);
                auto paramType = methodType.getInput(index + 1);
                if (argument.getType() != paramType)
                {
                    auto castResult = cast(noLocation, paramType, argument, genContext);
                    if (castResult.failed_or_no_value())
                    {
                        eraseGeneratedFunction(funcOp);
                        return mlir::Value();
                    }

                    argument = V(castResult);
                }

                operands.push_back(argument);
            }

            auto method = builder.create<mlir_ts::GetMethodOp>(noLocation, methodType, bound);
            auto callOp = builder.create<mlir_ts::CallIndirectOp>(noLocation, method, operands);
            if (hasResult)
            {
                // handed on as `return f(x)` hands it: owned, and taken over by the return
                if (mth.ownsHeapMemory(noLocation, results.front()))
                {
                    callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    callOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                }

                builder.create<mlir_ts::ReturnValOp>(noLocation, callOp.getResult(0), entryOp.getReference());
            }

            builder.create<mlir_ts::ExitOp>(noLocation, hasResult ? entryOp.getReference() : mlir::Value());

            pushFunction(funcOp);
        }

        // the box is the adapter's own, as a closure's capture box is (resolveFunctionWithCapture): it holds a
        // reference to the bound method of its own, released with the box
        mlirGenRetainCaptured(location, mlir::ValueRange{value});
        auto boxValue = builder.create<mlir_ts::CaptureOp>(location, boxType, mlir::ValueRange{value});
        auto thunkRef = builder.create<mlir_ts::SymbolRefOp>(location, thunkType,
                                                             mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
        auto boundFuncVal = builder.create<mlir_ts::CreateBoundFunctionOp>(location, getBoundFunctionType(thunkType),
                                                                           boxValue, thunkRef);
        boundFuncVal->setAttr(OWNS_CAPTURE_ATTR_NAME, builder.getUnitAttr());
        builder.create<mlir_ts::RetainOp>(location, boundFuncVal);
        boundFuncVal->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        return boundFuncVal;
    }

    mlir::LogicalResult MLIRGenImpl::verifyFunctionCastRules(mlir::Location location, mlir::Type type, mlir::Value &value, mlir::Type &valueType, const GenContext &genContext)
    {
        if (mth.isAnyFunctionType(valueType) && mth.isAnyFunctionType(type)) {

            if (mth.isGenericType(valueType))
            {
                // need to instantiate generic method
                auto result = instantiateSpecializedFunction(location, value, type, genContext);
                EXIT_IF_FAILED(result);

                // An arrow that captures comes back as a new value, the closure bound over its
                // captured variables; the old reference is the bare function and calling it reads
                // the captures through a null pointer (`new W((v) => { seen += 1; })`). Without
                // captures the reference was retyped in place.
                if (auto resultValue = V(result))
                {
                    value = resultValue;
                }

                valueType = value.getType();
            }

            // A C variadic function is called with C's variadic convention and a TypeScript
            // function is not, so neither stands in for the other: through a value of the wrong
            // kind the extra arguments would land in the wrong registers.
            if (isCVarArgFunctionType(valueType) != isCVarArgFunctionType(type))
            {
                emitError(location) << TSLANG_CODE(20369) << "can't assign '"
                    << to_print(valueType) << "' to '" << to_print(type) << "': only one of them is a C variadic function";
                return mlir::failure();
            }

            // fall through to finish cast operation
            if (!mth.CanCastFunctionTypeToFunctionType(valueType, type))
            {
                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }

            if (!mth.isGenericType(type) && !mth.isGenericType(valueType))
            {
                // test fun types
                auto test = mth.TestFunctionTypesMatchWithObjectMethods(location, valueType, type);
                // a type guard given as a function returning boolean (`const p: (v: T) => boolean = isDef`) is taken
                // for a match, but its result is not a boolean: called through `p`, "'ts.Call' op result type
                // mismatch" (TSLANG 167)
                auto guardAsBoolean = false;
                if (auto srcFuncType = mth.GetFunctionType(valueType), destFuncType = mth.GetFunctionType(type);
                    srcFuncType && destFuncType && srcFuncType.getNumResults() == 1 && destFuncType.getNumResults() == 1
                    && isa_and_nonnull<mlir_ts::TypePredicateType>(srcFuncType.getResult(0))
                    && isa_and_nonnull<mlir_ts::BooleanType>(destFuncType.getResult(0)))
                {
                    guardAsBoolean = true;
                }

                // ...and a function given as one whose rest parameter holds what it takes (`(n: number) => number` as
                // `(...args: number[]) => number`, TSLANG 94)
                auto toRestArray = false;
                if (auto srcFuncType = mth.GetFunctionType(valueType), destFuncType = mth.GetFunctionType(type);
                    srcFuncType && destFuncType && !srcFuncType.isVarArg() && restArrayOf(destFuncType))
                {
                    toRestArray = true;
                }

                // ...and one with a rest parameter given as a type without one: an array the type passes is the rest
                // array's element, not the array (`(...r: any[]) => ...` as `(a: any[]) => void`), so the same
                // parameter types are no match
                auto fromRest = false;
                if (auto srcFuncType = mth.GetFunctionType(valueType), destFuncType = mth.GetFunctionType(type);
                    srcFuncType && destFuncType && restArrayOf(srcFuncType) && !destFuncType.isVarArg()
                    && !destFuncType.isCVarArg())
                {
                    fromRest = true;
                    if (test.result == MatchResultType::Match)
                    {
                        test = {MatchResultType::NotMatchArg, srcFuncType.getNumInputs() - 1};
                    }
                }

                // fewer parameters, more optional ones, a result given as `void` (`let f: () => void = n`) or
                // widened (`() => string` as `() => string | number`): adaptableSignature
                // (and a parameter of another type, which an adapter converts: `any` given where the function takes
                // a `string` - adaptableSignature says which)
                if (guardAsBoolean || toRestArray || fromRest || test.result == MatchResultType::NotMatchArgCount
                    || test.result == MatchResultType::NotMatchArg
                    || test.result == MatchResultType::NotMatchResultCount
                    || test.result == MatchResultType::NotMatchResult)
                {
                    if (auto thunk = fewerParametersThunk(location, value, type, genContext))
                    {
                        value = thunk;
                        valueType = thunk.getType();
                        test = mth.TestFunctionTypesMatchWithObjectMethods(location, valueType, type);
                    }
                    // a function value known at run time only (a parameter, `val.something` read off an object)
                    // has no function of its own to thunk: it goes into a box, and the adapter bound to it calls it
                    else if (auto adapter = functionValueAdapter(location, value, type, genContext))
                    {
                        value = adapter;
                        valueType = adapter.getType();
                        return mlir::success();
                    }
                }

                if (test.result != MatchResultType::Match)
                {
                    // an adapter would do, but -mm=own does not make one for a value read at run time yet
                    auto ownAdapterRefused = false;
                    auto srcType = mth.GetFunctionType(valueType);
                    auto destType = mth.GetFunctionType(type);
                    if (compileOptions.memoryModel == MemoryModelOwn && srcType && destType)
                    {
                        auto visibleInputs = [](mlir::Type type, mlir_ts::FunctionType funcType) {
                            mlir::ArrayRef<mlir::Type> inputs = funcType.getInputs();
                            return isa<mlir_ts::BoundFunctionType>(type) && !inputs.empty() ? inputs.drop_front() : inputs;
                        };

                        bool dropResult;
                        size_t fixedCount;
                        auto restArray = restArrayOf(destType);
                        ownAdapterRefused = (restArray && !srcType.isVarArg() ? adaptableToRestArray(visibleInputs(valueType, srcType), srcType.getResults(),
                                                                 visibleInputs(type, destType), destType.getResults(),
                                                                 restArray, dropResult, fixedCount)
                                          : adaptableSignature(visibleInputs(valueType, srcType), srcType.getResults(),
                                                               visibleInputs(type, destType), destType.getResults(),
                                                               dropResult));
                    }

                    emitFunctionTypeMismatch(location, valueType, type, test, ownAdapterRefused);
                    return mlir::failure();
                }

                if (auto adapter = boundMethodWiderTypeAdapter(location, value, type, genContext))
                {
                    value = adapter;
                    valueType = adapter.getType();
                }
            }
        }

        return mlir::success();
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::castExtensionFunctionType(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type valueType)
    {
        if (auto extFuncType = dyn_cast<mlir_ts::ExtensionFunctionType>(valueType))
        {
            if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(type))
            {
                auto boundFunc = createBoundMethodFromExtensionMethod(location, value.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>());
                return V(builder.create<mlir_ts::CastOp>(location, type, boundFunc));
            }

            if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(type))
            {
                auto boundFunc = createBoundMethodFromExtensionMethod(location, value.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>());
                return V(builder.create<mlir_ts::CastOp>(location, type, boundFunc));
            }
        }

        return std::nullopt;
    }

    // Two types whose values are held in ways that have nothing to do with one another: a number, a text, a record (an object
    // literal, a tuple, a @value's fields), an array, a class's object, an interface, a function. One is never the other as
    // it is, and a conversion there is (a record made a class's object, anything's text, its truth) is made before this is
    // asked. The cast went on to the lowering, which warned (20005) and gave a meaningless value, or, where both are a
    // pointer, read one as the other without a word (#2437).
    bool MLIRGenImpl::areHeldUnalike(mlir::Type type, mlir::Type valueType)
    {
        enum class Held { Unknown, Number, Text, Record, Array, Class, Interface, Function };
        std::function<Held(mlir::Type)> heldAs = [&](mlir::Type heldType) {
            heldType = mth.stripLiteralType(heldType);
            if (auto enumType = dyn_cast<mlir_ts::EnumType>(heldType))
            {
                return heldAs(enumType.getElementType());
            }

            if (heldType.isIntOrIndexOrFloat()
                || isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::CharType, mlir_ts::BigIntType>(heldType))
            {
                return Held::Number;
            }

            if (isa<mlir_ts::StringType>(heldType))
            {
                return Held::Text;
            }

            // (`object`, whose fields are not known, takes any object; `{}` takes anything)
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(heldType))
            {
                heldType = objectType.getStorageType();
                if (!isa_and_nonnull<mlir_ts::TupleType, mlir_ts::ConstTupleType>(heldType))
                {
                    return Held::Unknown;
                }
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(heldType))
            {
                return tupleType.size() == 0 ? Held::Unknown : Held::Record;
            }

            if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(heldType))
            {
                return constTupleType.size() == 0 ? Held::Unknown : Held::Record;
            }

            if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(heldType))
            {
                return Held::Array;
            }

            if (isa<mlir_ts::ClassType>(heldType))
            {
                return Held::Class;
            }

            if (isa<mlir_ts::InterfaceType>(heldType))
            {
                return Held::Interface;
            }

            return !isa<mlir_ts::OptionalType>(heldType) && mth.isAnyFunctionType(heldType) ? Held::Function : Held::Unknown;
        };

        // anything is true or false, and has a text
        auto to = heldAs(type);
        if (to == Held::Unknown || to == Held::Text || isa<mlir_ts::BooleanType>(mth.stripLiteralType(type)))
        {
            return false;
        }

        auto from = heldAs(valueType);
        if (from == Held::Unknown || from == to)
        {
            return false;
        }

        // a text read as a number (`<number>"5"`)
        if (from == Held::Text && to == Held::Number)
        {
            return false;
        }

        // an interface without members takes any value, and one is read as its object's class (both are casts of their own)
        if (to == Held::Interface)
        {
            return false;
        }

        return !(from == Held::Interface && to == Held::Class);
    }

    mlir::LogicalResult MLIRGenImpl::verifyCastCompatibility(mlir::Location location, mlir::Type type, mlir::Type valueType)
    {
        if (mth.isAnyFunctionType(valueType) &&
            !mth.isAnyFunctionType(type, true)
            && !isa<mlir_ts::OpaqueType>(type)
            && !isa<mlir_ts::AnyType>(type)
            && !isa<mlir_ts::BooleanType>(type)) {
            // a union is what the function was most likely meant for: say which of its function members
            // it does not match, instead of naming the whole union
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                // `(() => number) | null` has no tag: it is the function's own value, null an empty
                // one, as `C | null` is the class's pointer. A function of that type is stored as it is
                // (castToNullableUnionType has made one of any other)
                mlir::Type baseType;
                if (!mth.isUnionTypeNeedsTag(location, unionType, baseType) && baseType == valueType)
                {
                    return mlir::success();
                }

                for (auto memberType : unionType.getTypes())
                {
                    if (!mth.isAnyFunctionType(memberType))
                    {
                        continue;
                    }

                    auto test = mth.TestFunctionTypesMatchWithObjectMethods(location, valueType, memberType);
                    if (test.result != MatchResultType::Match)
                    {
                        emitFunctionTypeMismatch(location, valueType, memberType, test);
                        return mlir::failure();
                    }
                }
            }

            emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
            return mlir::failure();
        }

        if (isa<mlir_ts::ArrayType>(type) && isa<mlir_ts::TupleType>(valueType)
            || isa<mlir_ts::TupleType>(type) && isa<mlir_ts::ArrayType>(valueType))
        {
            auto error = emitError(location);
            error << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
            // (tupleAsReadonlyArray)
            if (isTupleOfElements(valueType))
            {
                error << ": a tuple is a value, so the array is a copy of it, and what is written to it is not seen in the tuple. "
                         "Write `[...t]` to give a copy, or declare what it is given for as `readonly`";
            }

            return mlir::failure();
        }

        if (auto valueArrayType = dyn_cast<mlir_ts::ArrayType>(valueType))
        {
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
            {
                llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> typeParamsWithArgs;
                auto extendsResult = mth.extendsType(location, valueArrayType.getElementType(), arrayType.getElementType(), typeParamsWithArgs);
                // (`any[]` and `unknown[]` are one array)
                auto isBox = [](mlir::Type type) { return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type); };
                // (and an `any[]` given as a `T[]`, as TypeScript takes any where a T is: each element is cast, checked at
                // run time - `a.reduce((acc, x) => acc.concat(...), [])` given as a `number[]`, #1840)
                if (extendsResult != ExtendsResult::True
                    && !(isBox(valueArrayType.getElementType()) && isBox(arrayType.getElementType()))
                    && !isa<mlir_ts::AnyType>(valueArrayType.getElementType())
                    // (pairs with whole numbers given for pairs of numbers, as an `int[]` is given for a `number[]`)
                    && integersAsNumbers(valueArrayType.getElementType()) != arrayType.getElementType())
                {
                    emitError(location) << TSLANG_CODE(20370) << "invalid cast from " << to_print(valueType) << " to " << to_print(type)
                        << " as element type " << to_print(arrayType.getElementType()) << " is not base of type "
                        << to_print(valueArrayType.getElementType());
                    return mlir::failure();
                }
            }
        }

        // Two specializations of one generic class keep fields of different types in the same
        // place: `const b: Box<string> = new Box<number>(1)` read a number as a string and crashed.
        // One's type arguments have to extend the other's - Box<Derived> as Box<Base>, or back as
        // a downcast - which is TypeScript's rule for a type assertion as well.
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            if (auto valueClassType = dyn_cast<mlir_ts::ClassType>(valueType))
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                auto valueClassInfo = getClassInfoByFullName(valueClassType.getName().getValue());
                if (classInfo && valueClassInfo && classInfo->originClassType
                    && classInfo->originClassType == valueClassInfo->originClassType)
                {
                    if (noteIntegerInstanceGivenAs(valueType, type))
                    {
                        return mlir::success();
                    }

                    llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> typeParamsWithArgs;
                    if (!isTrue(mth.extendsType(location, valueType, type, typeParamsWithArgs))
                        && !isTrue(mth.extendsType(location, type, valueType, typeParamsWithArgs)))
                    {
                        emitError(location) << TSLANG_CODE(20371) << "type " << to_print(valueType) << " is not assignable to type " << to_print(type);
                        return mlir::failure();
                    }

                    // ...and a type argument that is `any` (or `unknown`) on one side only: such a value is held boxed,
                    // the other's as itself, so the object can't be read as the other (`let c = new Set([])`, a
                    // Set<any>, given a Set<number>: its numbers were read as boxes, and the program crashed, #1917)
                    auto isBox = [](mlir::Type type) { return isa_and_nonnull<mlir_ts::AnyType, mlir_ts::UnknownType>(type); };
                    for (auto &typeArg : classInfo->typeParamsWithArgs)
                    {
                        auto valueTypeArg = valueClassInfo->typeParamsWithArgs.find(typeArg.getKey());
                        if (valueTypeArg == valueClassInfo->typeParamsWithArgs.end())
                        {
                            continue;
                        }

                        auto destArg = typeArg.getValue().second;
                        auto srcArg = valueTypeArg->getValue().second;
                        if (destArg && srcArg && isBox(destArg) != isBox(srcArg))
                        {
                            emitError(location) << TSLANG_CODE(20371) << "type " << to_print(valueType) << " is not assignable to type "
                                                << to_print(type) << ": a " << typeArg.getKey() << " of " << to_print(isBox(destArg) ? destArg : srcArg)
                                                << " is kept boxed, one of " << to_print(isBox(destArg) ? srcArg : destArg)
                                                << " is not: give the variable the type of what it holds";
                            return mlir::failure();
                        }

                        // `m as Map<string, number>` of a `Map<string, number | undefined>`: the same (a Record is
                        // converted, castDictionaryHeldDifferently)
                        if (isHeldDifferently(location, destArg, srcArg))
                        {
                            emitError(location) << TSLANG_CODE(20371) << "type " << to_print(valueType) << " is not assignable to type "
                                                << to_print(type) << ": a " << typeArg.getKey() << " of " << to_print(srcArg)
                                                << " is not kept as one of " << to_print(destArg)
                                                << " is: give the variable the type of what it holds";
                            return mlir::failure();
                        }
                    }
                }
            }
        }

        if (isa<mlir_ts::ClassType>(type) || isa<mlir_ts::InterfaceType>(type))
        {
            if (isa<mlir_ts::NumberType>(valueType)
                || isa<mlir_ts::BooleanType>(valueType)
                || isa<mlir_ts::StringType>(valueType)
                || isa<mlir_ts::BigIntType>(valueType)
                || isa<mlir::IntegerType>(valueType)
                || isa<mlir::FloatType>(valueType))
            {
                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }
        }

        if (isa<mlir_ts::ClassType>(valueType) || isa<mlir_ts::InterfaceType>(valueType))
        {
            if (isa<mlir_ts::NumberType>(type)
                || isa<mlir_ts::BigIntType>(type)
                || isa<mlir::IntegerType>(type)
                || isa<mlir::FloatType>(type))
            {
                emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
                return mlir::failure();
            }
        }

        if (areHeldUnalike(type, valueType))
        {
            emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(valueType) << " to " << to_print(type);
            return mlir::failure();
        }

        if (mlir::failed(verifyUnrelatedClassCast(location, type, valueType)))
        {
            return mlir::failure();
        }

        return mlir::success();
    }

    // Two classes where neither extends the other are compatible by their members, as in
    // TypeScript: `const b: B = new A()` with `A { v: number }` and `B { v: string }` compiled to a
    // plain cast, and reading `b.v` read a number as a string and crashed. Like an assertion, the
    // cast needs one side's fields to be found in the other with types that extend them.
    mlir::LogicalResult MLIRGenImpl::verifyUnrelatedClassCast(mlir::Location location, mlir::Type type, mlir::Type valueType)
    {
        std::string mismatch;
        if (areIncompatibleUnrelatedClasses(location, type, valueType, mismatch))
        {
            emitError(location) << TSLANG_CODE(20372) << "type " << to_print(valueType) << " is not assignable to type " << to_print(type) << ": " << mismatch;
            return mlir::failure();
        }

        return mlir::success();
    }

    bool MLIRGenImpl::areIncompatibleUnrelatedClasses(mlir::Location location, mlir::Type type, mlir::Type valueType, std::string &mismatch)
    {
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        auto valueClassType = dyn_cast<mlir_ts::ClassType>(valueType);
        if (!classType || !valueClassType || classType == valueClassType
            || mth.isGenericType(classType) || mth.isGenericType(valueClassType))
        {
            return false;
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        auto valueClassInfo = getClassInfoByFullName(valueClassType.getName().getValue());
        if (!classInfo || !valueClassInfo
            || classInfo->hasBase(valueClassType) || valueClassInfo->hasBase(classType)
            // two specializations of one generic compare by their type arguments
            || (classInfo->originClassType && classInfo->originClassType == valueClassInfo->originClassType))
        {
            return false;
        }

        // only an F is an F: a call on a @final class is a direct call to its own method, which
        // would run on the other class's fields
        if (classInfo->isFinal)
        {
            mismatch = "'" + classInfo->name.str() + "' is @" FINAL_DECORATOR;
            return true;
        }

        // the data fields, inherited ones included; not the internal ones (.vtbl) nor the storage
        // a derived class embeds for its base
        std::function<void(ClassInfo::TypePtr, llvm::StringMap<mlir::Type> &)> collectFields =
            [&](ClassInfo::TypePtr info, llvm::StringMap<mlir::Type> &fields) {
                for (auto &base : info->baseClasses)
                {
                    collectFields(base, fields);
                }

                auto storageType = dyn_cast<mlir_ts::ClassStorageType>(info->classType.getStorageType());
                if (!storageType)
                {
                    return;
                }

                for (auto &field : storageType.getFields())
                {
                    auto strId = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    if (!strId || strId.getValue().starts_with(".")
                        || llvm::any_of(info->baseClasses, [&](auto &base) { return strId.getValue() == base->fullName; }))
                    {
                        continue;
                    }

                    fields[strId.getValue()] = field.type;
                }
            };

        llvm::StringMap<mlir::Type> fields;
        llvm::StringMap<mlir::Type> valueFields;
        collectFields(classInfo, fields);
        collectFields(valueClassInfo, valueFields);

        // every field of `to` is in `from`, of a type that extends it
        auto fits = [&](llvm::StringMap<mlir::Type> &from, llvm::StringMap<mlir::Type> &to, std::string &mismatch) {
            for (auto &field : to)
            {
                auto found = from.find(field.getKey());
                if (found == from.end())
                {
                    mismatch = "'" + field.getKey().str() + "' is missing";
                    return false;
                }

                llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> typeParamsWithArgs;
                if (!isTrue(mth.extendsType(location, found->getValue(), field.getValue(), typeParamsWithArgs)))
                {
                    mismatch = "'" + field.getKey().str() + "' is " + to_print(found->getValue()) + ", not " + to_print(field.getValue());
                    return false;
                }
            }

            return true;
        };

        // A value given where the class is expected (`f(new A())` for `f(s: B)`) has all of its fields and its
        // methods: a call on it is a call of the expected class's method, which ran on the other class's object -
        // B's `has` on an A (#1928), or a library Set's on a set-like class, which crashed (#1916). Methods are
        // compared by name: what one of them takes is the class's own business.
        std::function<void(ClassInfo::TypePtr, llvm::StringSet<> &)> collectMethods =
            [&](ClassInfo::TypePtr info, llvm::StringSet<> &methods) {
                for (auto &base : info->baseClasses)
                {
                    collectMethods(base, methods);
                }

                for (auto &method : info->methods)
                {
                    if (method.isStatic || method.name.empty() || method.name[0] == '.' || method.name == CONSTRUCTOR_NAME)
                    {
                        continue;
                    }

                    methods.insert(method.name);
                }
            };

        llvm::StringSet<> methods;
        llvm::StringSet<> valueMethods;
        collectMethods(classInfo, methods);
        collectMethods(valueClassInfo, valueMethods);
        for (auto &method : methods)
        {
            if (!valueMethods.contains(method.getKey()))
            {
                mismatch = "method '" + method.getKey().str() + "' is missing";
                return true;
            }
        }

        // the fields: one side's in the other, as an assertion takes them
        std::string reverseMismatch;
        return !fits(valueFields, fields, mismatch) && !fits(fields, valueFields, reverseMismatch);
    }

    ValueOrLogicalResult MLIRGenImpl::castPrimitiveTypeFromAny(mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext)
    {
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto withObjectValueOf = mlir::isa<mlir_ts::NumberType>(type) && compileOptions.memoryModel != MemoryModelOwn
                                 && unboxObjectValueOfDepth == 0;
        // (under own, where an object literal's valueOf is not asked, the helper is in two parts as well - see below -
        // under a name of its own: a cast made inside it makes the helper in one part, #2502)
        auto inTwoParts = withObjectValueOf
                          || (mlir::isa<mlir_ts::NumberType>(type) && compileOptions.memoryModel == MemoryModelOwn
                              && unboxObjectValueOfDepth == 0);
        // (the helper's body is the same in every module: one of a name is kept of a program's, whichever module's it is)
        auto helperName = std::string("unbox") + (withObjectValueOf ? "_o" : inTwoParts ? "_s" : "");
        auto funcNameStr = "." + helperName;
        auto funcName = StringRef(funcNameStr);

        // we need to remove current implementation as we have different implementation per union type
        removeGenericFunctionMap(funcName);
        
        // TODO: must be improved
        stringstream ss;

        StringMap<boolean> typeOfs;
        SmallVector<mlir::Type> classInstances;

        // A number of an `any` is asked for in loops, and the helper that answers for every type is far too long to be
        // inlined there: each `any` a program made and read back was a box on the heap (7 times slower under gc). So the
        // helper called answers for a number and an s32, and leaves the rest to another (`_rest`), never inlined into it
        auto isSplit = inTwoParts;
        auto restName = helperName + UNBOX_REST_SUFFIX;
        if (isSplit)
        {
            removeGenericFunctionMap("." + restName);
        }

        // An object literal's valueOf (below), in a function of its own. What it gives is narrowed by `typeof`, not cast
        // (a cast of an `any` to a number is this helper, made again while it is being made; one made inside it leaves
        // this out: unboxObjectValueOfDepth)
        if (withObjectValueOf)
        {
            removeGenericFunctionMap(".unbox_object_value");
            ss << S("function __unbox_object_value<T>(a: any) : T {\nconst vo = a.valueOf();");
            for (auto kind : {"number", "s32", "i32", "u32", "f64", "f32", "s64", "i64", "u64"})
            {
                ss << "\nif (typeof vo == '" << kind << "') return <number>vo;";
            }

            ss << S("\nthrow \"Can't cast from any type\";\n}\n");
        }

        ss << S("function __") << stows(isSplit ? restName : helperName) << S("<T>(a: any) : T {\nconst b = a;\n");
        auto subType = type;
        auto hasUnsupportedType = false;
        mlir::TypeSwitch<mlir::Type>(subType)
            .Case<mlir_ts::BooleanType>([&](auto _) { typeOfs["boolean"] = true; })
            .Case<mlir_ts::TypePredicateType>([&](auto _) { typeOfs["boolean"] = true; })
            .Case<mlir_ts::NumberType>([&](auto _) { typeOfs["number"] = true; })
            .Case<mlir_ts::StringType>([&](auto _) { typeOfs["string"] = true; })
            .Case<mlir_ts::CharType>([&](auto _) { typeOfs["char"] = true; })
            .Case<mlir::IntegerType>([&](auto intType_) {
                if (intType_.isSignless()) typeOfs["i" + std::to_string(intType_.getWidth())] = true; else
                if (intType_.isSigned()) typeOfs["s" + std::to_string(intType_.getWidth())] = true; else
                if (intType_.isUnsigned()) typeOfs["u" + std::to_string(intType_.getWidth())] = true; })
            .Case<mlir::FloatType>([&](auto floatType_) { typeOfs["f" + std::to_string(floatType_.getWidth())] = true; })
            .Case<mlir::IndexType>([&](auto _) { typeOfs["index"] = true; })
            .Case<mlir_ts::BigIntType>([&](auto _) { typeOfs["bigint"] = true; })
            .Case<mlir_ts::SymbolType>([&](auto _) { typeOfs["symbol"] = true; })
            .Case<mlir_ts::FunctionType>([&](auto _) { typeOfs["function"] = true; })
            .Case<mlir_ts::BoundFunctionType>([&](auto _) { typeOfs["function"] = true; })
            .Case<mlir_ts::HybridFunctionType>([&](auto _) { typeOfs["function"] = true; })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto _) { typeOfs["function"] = true; })
            .Case<mlir_ts::ConstructFunctionType>([&](auto _) { typeOfs["function"] = true; })
            .Case<mlir_ts::ClassType>([&](auto classType_) { typeOfs["class"] = true; classInstances.push_back(classType_); })
            .Case<mlir_ts::InterfaceType>([&](auto _) { typeOfs["interface"] = true; })
            // A handle's tag names it "object" (TypeOfOpHelper), and there is no `instanceof` for a
            // handle, so the name is all that is checked: an `any` holding a Shared<B> passes for a
            // Shared<A>, as would any other value tagged "object" (own spec 23.7).
            .Case<mlir_ts::SharedType>([&](auto _) { typeOfs["object"] = true; })
            .Case<mlir_ts::WeakRefType>([&](auto _) { typeOfs["object"] = true; })
            // TODO: we can't use null type here and undefined otherwise code will be cycling 
            // due to issue with TypeOf == 'null' as it should denounce UnionType into Single Type
            // review code to use null in "TypeGuard"
            .Case<mlir_ts::NullType>([&](auto _) { /* TODO: uncomment when finish with TypeGuard and null */ /*typeOfs["null"] = true;*/ })
            .Case<mlir_ts::UndefinedType>([&](auto _) { /* TODO: I don't think we need any code here */ /*typeOfs["undefined"] = true;*/ })
            .Default([&](auto type) {
                LLVM_DEBUG(llvm::dbgs() << "\n\t TypeOf NOT IMPLEMENTED for Type: " << type << "\n";);
                hasUnsupportedType = true;
            });

        if (hasUnsupportedType)
        {
            emitError(location) << TSLANG_CODE(20373) << "Cast from 'any' to " << to_print(type) << " is not supported";
            return mlir::failure();
        }

        auto next = false;
        for (auto& pair : typeOfs)
        {
            if (next) ss << S(" else ");

            ss << S("if (typeof a == '");
            ss << stows(pair.getKey().str());
            ss << S("') ");
            if (pair.getKey() == "class")
            {
                ss << S("{ \n");

                // a class's box holding no object (`c ? new P() : null` is a P, boxed as one): null, not an
                // `instanceof` reading the vtable of nothing
                if (!classInstances.empty())
                {
                    // (compared through a cast, so that `a` keeps its type: narrowed to null it can't be a class)
                    ss << S("if ((<Opaque>a) === null) return <TYPE_INST_ALIAS0>a;\n");
                }

                for (auto [index, _] : enumerate(classInstances))
                {
                    ss << S("if (a instanceof TYPE_INST_ALIAS");
                    ss << index;
                    ss << S(") return a;\n");
                }

                ss << S(" }\n");

                // An `any` holding an interface value holds an object behind it, which may be one
                // of these classes: the interface's vtable answers (INTERFACE_VTABLE_HEADER_SLOTS).
                // `b` is `a` before `typeof` narrowed it to the first word of the box.
                if (!typeOfs.contains("interface"))
                {
                    ss << S(" else if (typeof a == 'interface') { const i = <TYPE_ANY_INTERFACE_ALIAS>b;\n");
                    for (auto [index, _] : enumerate(classInstances))
                    {
                        ss << S("if (i instanceof TYPE_INST_ALIAS");
                        ss << index;
                        ss << S(") return <TYPE_INST_ALIAS");
                        ss << index;
                        ss << S(">i;\n");
                    }

                    ss << S(" }\n");
                }
            }
            else
            {
                ss << S("return a;\n");
            }

            next = true;
        }

        if (isa<mlir_ts::BooleanType>(type)
            || isa<mlir_ts::TypePredicateType>(type)
            || isa<mlir_ts::NumberType>(type)
            || isa<mlir_ts::StringType>(type)
            || isa<mlir_ts::CharType>(type)
            || isa<mlir_ts::BigIntType>(type)            
            || isa<mlir_ts::NullType>(type)
            || isa<mlir_ts::UndefinedType>(type)
            || isa<mlir::IntegerType>(type)
            || isa<mlir::FloatType>(type)
            || isa<mlir::IndexType>(type))
        {
            // TODO: maybe we need conditional rule here
            ss << "\nif (typeof a == 'number') return a;";
            ss << "\nif (typeof a == 'string') return a;";
            ss << "\nif (typeof a == 'boolean') return a;";
            ss << "\nif (typeof a == 'f32') return a;";
            ss << "\nif (typeof a == 'i32') return a;";
            ss << "\nif (typeof a == 's32') return a;";
            ss << "\nif (typeof a == 'u32') return a;";
            ss << "\nif (typeof a == 'bigint') return a;";
            ss << "\nif (typeof a == 'f64') return a;";
            ss << "\nif (typeof a == 'i64') return a;";
            ss << "\nif (typeof a == 's64') return a;";
            ss << "\nif (typeof a == 'u64') return a;";
            ss << "\nif (typeof a == 'char') return a;";
            ss << "\nif (typeof a == 'index') return a;";
            // TODO: we can't use it without compile_rt(fixtfsi)
            //ss << "\nif (typeof a == 'f128') return a;";
            // TODO: we can't use it without compile_rt(extendhfsf2)
            //ss << "\nif (typeof a == 'f16') return a;";
            ss << "\nif (typeof a == 'i16') return a;";
            ss << "\nif (typeof a == 's16') return a;";
            ss << "\nif (typeof a == 'u16') return a;";
            ss << "\nif (typeof a == 'i8') return a;";
            ss << "\nif (typeof a == 's8') return a;";
            ss << "\nif (typeof a == 'u8') return a;";

            if (mlir::isa<mlir_ts::StringType>(type)) {
                ss << "\nif (typeof a == 'undefined') return 'undefined';";
                ss << "\nif (typeof a == 'null') return 'null';";
            }

            // a number of an `any` holding undefined is NaN and of one holding null 0, as Number() gives (it threw
            // "Can't cast from any type"). An integer has no NaN: it is 0 for both, as JavaScript's integer
            // conversion (ToInt32: `undefined | 0`) gives. (Arithmetic and ordering read an `any` as a number, so
            // `u + 1` is NaN.) Not f16 or f128, whose conversions need compiler-rt (above)
            auto floatType = dyn_cast<mlir::FloatType>(type);
            auto isFloat = mlir::isa<mlir_ts::NumberType>(type)
                || (floatType && (floatType.getWidth() == 32 || floatType.getWidth() == 64));
            auto isInteger = mlir::isa<mlir::IntegerType>(type) || mlir::isa<mlir::IndexType>(type);
            if (isFloat) {
                ss << "\nif (typeof a == 'undefined') return NaN;";
            }

            // an object's number is its valueOf's (`(m as any) > 300` of a class with valueOf, #1837), or its
            // [Symbol.toPrimitive]("number")'s: asked of the object, whose class's table has the function that gives it. It was
            // asked of each class with a valueOf this module knew, and one module's helper stood for every module's (#2617).
            // (Not through the `any`'s keys: reading them unboxes a number, which made this helper again)
            if (mlir::isa<mlir_ts::NumberType>(type))
            {
                ss << "\nif (typeof a == 'class') {\nif ((<Opaque>a) === null) return 0;\nconst cn = __class_number(a);"
                      "\nif (cn != null) return (<(o: Opaque) => number>cn)(<Opaque>a);\n}";
                // ...and the object behind an interface value, asked as itself. (Not in the function that is inlined, below: a
                // box a loop makes and reads back was no more left out)
                ss << "\nif (typeof a == 'interface') return __" << stows(isSplit ? restName : helperName)
                   << "<T>(__interface_object_box(<TYPE_ANY_INTERFACE_ALIAS>b));";
                // an object literal's (`const o: any = { valueOf() { return 1; } }`, #1902)
                if (withObjectValueOf)
                {
                    ss << "\nif (typeof a == 'object') return __unbox_object_value<T>(b);";
                }
            }

            if (isInteger) {
                ss << "\nif (typeof a == 'undefined') return 0;";
            }

            if (isFloat || isInteger) {
                ss << "\nif (typeof a == 'null') return 0;";
            }

            // `if (a)` and `!a` of an `any` holding undefined or null: false, as in JavaScript -
            // it threw "Can't cast from any type"
            if (mlir::isa<mlir_ts::BooleanType>(type) || mlir::isa<mlir_ts::TypePredicateType>(type)) {
                ss << "\nif (typeof a == 'undefined') return false;";
                ss << "\nif (typeof a == 'null') return false;";
            }
        }

        // Every falsy value - 0, NaN, "", false, null, undefined, 0n - is a primitive answered above.
        // What is left - a class instance, an object, an array, a function - is truthy, as in
        // JavaScript: `if (a)` of an `any` holding one threw instead.
        if (mlir::isa<mlir_ts::BooleanType>(type) || mlir::isa<mlir_ts::TypePredicateType>(type))
        {
            ss << "\nreturn true;\n";
        }
        else
        {
            ss << "\nthrow \"Can't cast from any type\";\n";
        }

        ss << S("}\n");

        if (isSplit)
        {
            ss << S("function __") << stows(helperName) << S("<T>(a: any) : T {\nconst b = a;\n");
            ss << S("if (typeof a == 'number') return a;\nif (typeof a == 's32') return a;\nreturn __");
            ss << stows(restName) << S("<T>(b);\n}\n");
        }

        auto src = ss.str();

        // The generated function's body is generated when the call below instantiates it, not when
        // it is parsed, so the call site has to stay the location until then. Without it a
        // diagnostic there took the generated text's offset as a position in the user's file - an
        // error reported inside a comment on line 1.
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;

        if (mlir::failed(parsePartialStatements(src)))
        {
            assert(false);
            return mlir::failure();
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);

        assert(funcResult);

        GenContext funcCallGenContext(genContext);
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", type);

        for (auto [index, instanceOfType] : enumerate(classInstances))
        {
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_INST_ALIAS" + std::to_string(index), instanceOfType);
        }

        // Any interface type will do to read an interface value back out of the box: they all
        // lower to one layout, and nothing but the vtable and `this` is read from it. A private
        // name of its own keeps it from being looked up as a declared interface.
        funcCallGenContext.typeAliasMap.insert(
            {"TYPE_ANY_INTERFACE_ALIAS",
             mlir_ts::InterfaceType::get(builder.getContext(), mlir::FlatSymbolRefAttr::get(builder.getContext(), ".any_interface"))});

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(value);

        NodeFactory nf(NodeFactoryFlags::None);
        unboxObjectValueOfDepth += isSplit ? 1 : 0;
        auto result = mlirGenCallExpression(
            location,
            funcResult,
            {
                nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
            },
            operands,
            funcCallGenContext);
        unboxObjectValueOfDepth -= isSplit ? 1 : 0;
        return result;
    }

    // the classes `any` to an interface asks about (castAnyToInterface): those with a vtable for it, and the module's
    // other classes, which throw
    void MLIRGenImpl::collectAnyToInterfaceClasses(InterfaceInfo::TypePtr interfaceInfo,
                                                   SmallVector<ClassInfo::TypePtr> &implementers,
                                                   SmallVector<ClassInfo::TypePtr> &others)
    {
        llvm::SmallPtrSet<ClassInfo *, 16> seenClasses;
        llvm::SmallPtrSet<NamespaceInfo *, 16> seenNamespaces;
        std::function<void(NamespaceInfo::TypePtr)> collectClasses = [&](NamespaceInfo::TypePtr namespaceInfo) {
            if (!seenNamespaces.insert(namespaceInfo.get()).second)
            {
                return;
            }

            for (auto &classEntry : namespaceInfo->classesMap)
            {
                auto classInfo = classEntry.getValue();
                // `instanceof` asks the class's `.instanceOf`, which a @value or @cpp class has none of
                if (!classInfo || !classInfo->classType || !classInfo->hasRTTI || classInfo->isValue
                    || classInfo->isCppVTable || !seenClasses.insert(classInfo.get()).second)
                {
                    continue;
                }

                // nor can a class be asked whose `..rtti` global is not there: an instance of a generic one that only the
                // discovery pass made (the `Map<string, int>` in a dictionary type that another module's getter returns).
                // The cast then failed, and a keys adapter that has one was left out without a word (RegExp's `groups`, #1654)
                if (!classInfo->isDynamicImport && !fullNameGlobalsMap.count(concat(classInfo->fullName, RTTI_NAME)))
                {
                    continue;
                }

                // it implements the interface, or one extending it (`Loud extends Speaker`): a class object of it is
                // the interface as a cast in the program would make it
                auto implementsIt = llvm::any_of(classInfo->implements, [&](const ImplementInfo &implementInfo) {
                    return implementInfo.interface && implementInfo.interface->isOrExtends(interfaceInfo.get());
                });
                // (a dictionary - what JSON.parse made - is read by the interface's fields, castAnyToInterface: one
                // asked as a class with a vtable for the interface failed on its fields, #1804)
                auto dictionary = StringRef(classInfo->fullName).starts_with("ObjectDictionary<");
                if (implementsIt
                    || (!dictionary && classInterfaceVTablesCast.contains(interfaceVTableNameForClass(classInfo, interfaceInfo))))
                {
                    implementers.push_back(classInfo);
                }
                else if (!classInfo->isDeclaration)
                {
                    others.push_back(classInfo);
                }
            }

            for (auto &namespaceEntry : namespaceInfo->namespacesMap)
            {
                collectClasses(namespaceEntry.getValue());
            }
        };

        collectClasses(rootNamespace);

    }

    // the function a call's result comes from (a direct call, or one through a symbol), or none
    StringRef MLIRGenImpl::calleeOfCall(mlir::Value result)
    {
        auto *op = result.getDefiningOp();
        while (op && op->getNumOperands() == 1 && !mlir::isa<mlir_ts::CallOp, mlir_ts::CallIndirectOp>(op)
               && op->getNumResults() == 1)
        {
            op = op->getOperand(0).getDefiningOp();
        }

        if (auto callOp = mlir::dyn_cast_or_null<mlir_ts::CallOp>(op))
        {
            return callOp.getCallee();
        }

        if (auto callIndirectOp = mlir::dyn_cast_or_null<mlir_ts::CallIndirectOp>(op))
        {
            if (auto symbolRefOp = callIndirectOp.getCallee().getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                return symbolRefOp.getIdentifier();
            }
        }

        return StringRef();
    }

    // An `any` to an interface cast asks the classes that had a vtable for the interface when it was made. One made by
    // a later body (a class given as the interface further down the module) was found by the discovery pass, which
    // generated every body first; a body that pass skips (cheap dry runs) is generated by this one alone, after the
    // cast. So at the end of the module, a cast whose interface has more classes now is made again, and its calls go
    // to the new function.
    void MLIRGenImpl::refreshAnyToInterfaceCasts(const GenContext &genContext)
    {
        auto casts = std::move(anyToInterfaceCasts);
        anyToInterfaceCasts.clear();
        llvm::StringMap<std::string> remade;
        for (auto &cast : casts)
        {
            if (cast.module != theModule.getOperation())
            {
                anyToInterfaceCasts.push_back(cast);
                continue;
            }

            if (remade.count(cast.callee))
            {
                continue;
            }

            SmallVector<ClassInfo::TypePtr> implementers;
            SmallVector<ClassInfo::TypePtr> others;
            collectAnyToInterfaceClasses(cast.interfaceInfo, implementers, others);
            if (implementers.size() == cast.implementers)
            {
                continue;
            }

            auto oldFunc = lookupModuleSymbol<mlir_ts::FuncOp>(cast.callee);
            if (!oldFunc)
            {
                continue;
            }

            // made in a function of its own, which goes: only the function it calls stays
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToEnd(theModule.getBody());
            // in no function's debug scope: what the module's last function left (--di: "!dbg attachment points at
            // wrong subprogram", its locals given that function's scope)
            DITableScopeT debugLateScope(debugScope);
            MLIRLocationGuard vgLoc(overwriteLoc);
            auto location = stripMetadata(oldFunc.getLoc());
            overwriteLoc = location;
            auto holderType = getFunctionType({}, {}, false);
            auto holder = builder.create<mlir_ts::FuncOp>(location, ".unbox_interface_holder", holderType);
            builder.setInsertionPointToStart(holder.addEntryBlock());
            auto anyValue = builder.create<mlir_ts::UndefOp>(location, getAnyType());
            GenContext lateGenContext(genContext);
            auto result = castAnyToInterface(location, cast.interfaceType, cast.interfaceInfo, anyValue, lateGenContext, true);
            auto callee = result && V(result) ? calleeOfCall(V(result)).str() : std::string();
            // What the cast evaluated on the way (evaluate) is in the scratch function, and may read what the holder
            // made: those uses go first, as a dummy function's do (GenContext::cleanFuncOp). Left in place, they
            // pointed into the freed holder, and clearTempModule wrote through them - into whatever had that memory
            // by then (a global's declaration: an access violation where the module's globals are given back, with
            // the allocator of the prebuilt LLVM, which gives freed blocks out again at once)
            eraseGeneratedFunction(holder);
            if (callee.empty() || callee == cast.callee)
            {
                continue;
            }

            if (mlir::failed(mlir::SymbolTable::replaceAllSymbolUses(oldFunc, builder.getStringAttr(callee), theModule)))
            {
                continue;
            }

            remade[cast.callee] = callee;
            if (mlir::SymbolTable::symbolKnownUseEmpty(oldFunc, theModule))
            {
                eraseGeneratedFunction(oldFunc);
            }
        }
    }

    // A cast of an `any` to an interface asks the classes this module knows, so its function is this module's own, as is each
    // instance of a generic function that calls it: made in two modules, one was kept for both, and the objects of the other
    // module's classes were refused (#2617). (Not a method its class's vtable names, nor what a type's descriptor names:
    // those are merged with the vtable and the descriptor.)
    void MLIRGenImpl::keepAnyToInterfaceCastsLocal()
    {
        llvm::StringMap<SmallVector<mlir_ts::FuncOp>> callersOf;
        llvm::StringSet<> named;
        SmallVector<mlir_ts::FuncOp> work;
        for (auto &op : theModule.getBody()->getOperations())
        {
            auto funcOp = dyn_cast<mlir_ts::FuncOp>(op);
            if (funcOp && funcOp.getName().starts_with(".unbox_interface"))
            {
                work.push_back(funcOp);
            }
        }

        if (work.empty())
        {
            return;
        }

        for (auto &op : theModule.getBody()->getOperations())
        {
            auto funcOp = dyn_cast<mlir_ts::FuncOp>(op);
            op.walk([&](mlir::Operation *inner) {
                auto symbol = isa<mlir_ts::CallOp>(inner) ? mlir::cast<mlir_ts::CallOp>(inner).getCallee()
                            : isa<mlir_ts::SymbolRefOp>(inner) ? mlir::cast<mlir_ts::SymbolRefOp>(inner).getIdentifier() : StringRef();
                if (symbol.empty())
                {
                    return;
                }

                if (funcOp)
                {
                    callersOf[symbol].push_back(funcOp);
                }
                else
                {
                    named.insert(symbol);
                }
            });
        }

        while (!work.empty())
        {
            auto funcOp = work.pop_back_val();
            if (!funcOp->hasAttr("specialization") || funcOp.getBody().empty() || named.contains(funcOp.getName())
                || funcOp->hasAttr(ANY_CALL_ADAPTER_ATTR_NAME))
            {
                continue;
            }

            funcOp->removeAttr("specialization");
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());
            llvm::append_range(work, callersOf.lookup(funcOp.getName()));
        }
    }

    // `any` to an interface. The box knows the kind of what it holds, not which interface an interface
    // value was made for, so the object behind it is asked what class it is (`instanceof`):
    // - a class with a vtable for the interface - it declares it, or a cast somewhere in the module
    //   makes one (classInterfaceVTablesCast, filled from the discovery pass on, so a cast later in
    //   the module counts) - gives the interface through that vtable, from a class object or an
    //   interface value alike;
    // - any other class of this module can't: no vtable for the interface was made for it, and none
    //   is made here (one made here would be a way to the class's fields that nothing else in the
    //   module shows), so the cast throws. A class object no class answers for throws too;
    // - an object literal boxed as it is (`typeof` 'object' or 'tuple'): no vtable can be laid out for it, so
    //   of an interface of fields only it gives an object of them, read from it by name (a copy, #1818), and
    //   of any other interface it throws;
    // - null and undefined give the null interface;
    // - anything else - an interface value over an object literal or a class of another module, a
    //   number used as a token - is read as the interface's pair, as before: an `any` holding the
    //   interface it is cast to round-trips.
    ValueOrLogicalResult MLIRGenImpl::castAnyToInterface(mlir::Location location, mlir_ts::InterfaceType interfaceType,
                                                         InterfaceInfo::TypePtr interfaceInfo, mlir::Value value,
                                                         const GenContext &genContext, bool late)
    {
        // of an interface with a field of itself (`interface N { l?: N }`), met in the cast to it: that function reads each
        // field as its type, and was made inside itself without end ("Type instantiation is excessively deep", #2185). A call
        // of a function of the interface, whose body has the cast. In there every interface met is cast so, one function each:
        // of two interfaces with fields of each other one was made twice
        if (llvm::is_contained(interfacesBeingUnboxed, interfaceType) || (unboxingInterfaceNested && !interfacesBeingUnboxed.empty()))
        {
            SmallVector<mlir::Type> outside;
            std::swap(outside, interfacesBeingUnboxed);
            auto restore = llvm::make_scope_exit([&]() { std::swap(outside, interfacesBeingUnboxed); });
            // (the functions of the casts made in here have a name of their own: the ones being made around it are not done)
            MLIRValueGuard<bool> nestedGuard(unboxingInterfaceNested);
            unboxingInterfaceNested = true;
            GenContext helperGenContext(genContext);
            helperGenContext.receiverType = mlir::Type();
            helperGenContext.inspectArguments = false;
            auto funcRef = ensureSourceHelper(location, "interface_of_any",
                "function __interface_of_any<TInterfaceOfAny>(__v: any): TInterfaceOfAny {\n"
                "    return <TInterfaceOfAny>__v;\n"
                "}\n", helperGenContext);
            if (!funcRef)
            {
                return mlir::failure();
            }

            helperGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", interfaceType);
            NodeFactory nf(NodeFactoryFlags::None);
            SmallVector<mlir::Value, 4> operands{value};
            return mlirGenCallExpression(location, funcRef,
                {nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>())}, operands, helperGenContext);
        }

        interfacesBeingUnboxed.push_back(interfaceType);
        auto unboxed = llvm::make_scope_exit([&]() { interfacesBeingUnboxed.pop_back(); });

        SmallVector<ClassInfo::TypePtr> implementers;
        SmallVector<ClassInfo::TypePtr> others;
        collectAnyToInterfaceClasses(interfaceInfo, implementers, others);

        // a dictionary - an object JSON.parse made (#1782) - given as an interface of fields only (`const o: Order =
        // JSON.parse(text)`): an object of the interface's fields, each read from it by name and cast to its type
        // (#1804). A copy: what is written through the interface is not seen in the dictionary.
        // So is an object literal boxed as it is (`ap.inner = { v: 5 }` of an interface field, #1818): its fields
        // are read by name through its keys adapter.
        SmallVector<std::pair<std::string, mlir::Type>> dictionaryFields;
        SmallVector<std::string> functionFields;
        auto fromFields = compileOptions.memoryModel != MemoryModelOwn;
        std::function<void(InterfaceInfo::TypePtr)> collectFields = [&](InterfaceInfo::TypePtr info) {
            if (!info || !info->methods.empty() || !info->accessors.empty() || !info->indexes.empty())
            {
                fromFields = false;
                return;
            }

            for (auto &field : info->fields)
            {
                auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
                // a function of the object can't be made one of the interface's object: that has no place for what it captured. One
                // that may be missing is left out, and the cast of an object that has it throws; one that must be there: no
                // object of the interface is made, and the cast throws as for one with methods. (Left out too, the object did not
                // fit the interface: the cast did not compile, nor the function that reads the interface's keys, #2892)
                if (id && field.type && mth.isAnyFunctionType(mth.stripOptionalType(field.type)))
                {
                    fromFields &= field.isConditional;
                    functionFields.push_back(id.getValue().str());
                    continue;
                }

                if (!id || !field.type || llvm::any_of(dictionaryFields, [&](auto &known) { return known.first == id.getValue(); }))
                {
                    fromFields &= !!id && !!field.type;
                    continue;
                }

                auto fieldType = field.isConditional && !isa<mlir_ts::OptionalType>(field.type)
                    ? mlir::Type(mlir_ts::OptionalType::get(field.type)) : field.type;
                dictionaryFields.push_back({id.getValue().str(), fieldType});
            }

            for (auto &extent : info->extends)
            {
                collectFields(std::get<1>(extent));
            }
        };
        if (fromFields)
        {
            collectFields(interfaceInfo);
        }

        fromFields &= !dictionaryFields.empty();
        auto fromDictionary = fromFields && !!getGenericClassInfoByFullName("ObjectDictionary");

        // the class of a dictionary of any values, asked by `instanceof` as an implementer is (by its generic's name
        // the instance's global was not there to ask)
        mlir_ts::ClassType dictionaryClassType;
        if (fromDictionary)
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<TypeNode> typeArguments;
            typeArguments.push_back(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>());
            auto dictionaryTypeNode = nf.createTypeReferenceNode(nf.createIdentifier(S("ObjectDictionary")).as<Node>(), typeArguments);
            // (in a context of its own: the class may be made here first, and its methods were made for the cast's
            // receiver - the interface - when made in the cast's context: `d["id"]` read as the interface)
            GenContext dictionaryGenContext{};
            dictionaryGenContext.allowPartialResolve = genContext.allowPartialResolve;
            dictionaryClassType = dyn_cast_or_null<mlir_ts::ClassType>(getType(dictionaryTypeNode, dictionaryGenContext));
        }

        // (asked by its fields, not as a class that implements the interface: its index signature is no field of it)
        if (dictionaryClassType)
        {
            // (nor one of other values, a `Record<string, string>`, #3058)
            auto isDictionary = [&](ClassInfo::TypePtr classInfo) {
                return classInfo->classType == dictionaryClassType || isDictionaryClass(classInfo->classType);
            };
            implementers.erase(std::remove_if(implementers.begin(), implementers.end(), isDictionary), implementers.end());
            others.erase(std::remove_if(others.begin(), others.end(), isDictionary), others.end());
        }

        // info, we add "_" extra as scanner append "_" in front of "__";
        // (one made at the end of the module has a name of its own: refreshAnyToInterfaceCasts)
        std::string funcName = late ? ".unbox_interface_late" : ".unbox_interface";
        if (unboxingInterfaceNested)
        {
            funcName += "_nested";
        }

        // the classes asked differ from one interface to another
        removeGenericFunctionMap(funcName);

        auto throwNotImplemented = [&](stringstream &ss, StringRef className) {
            ss << S("throw \"Can't cast from any: class '") << nameInGeneratedString(className)
               << S("' does not implement interface '") << nameInGeneratedString(interfaceInfo->fullName) << S("'\";\n");
        };

        // `a` narrowed by `typeof` is the first word of the box; `b` is the box
        stringstream ss;
        ss << S("function __") << convertUTF8toWide(funcName.substr(1)) << S("<TInterface>(a: any) : TInterface {\nconst b = a;\n");
        ss << S("if (typeof a == 'class') {\n");
        for (auto [index, _] : enumerate(implementers))
        {
            ss << S("if (a instanceof TYPE_INST_ALIAS") << index << S(") return a;\n");
        }

        for (auto [index, other] : enumerate(others))
        {
            ss << S("if (a instanceof TYPE_OTHER_ALIAS") << index << S(") ");
            throwNotImplemented(ss, other->fullName);
        }

        // (one of other values is read by its keys as an `any` is, #3058)
        for (auto ofAny : {true, false})
        {
            if (!dictionaryClassType)
            {
                break;
            }

            // (`b`, the box: a narrowed by it was read as the dictionary on past the block, in the `return` at the end)
            auto held = ofAny ? S("TYPE_DICT_ALIAS") : S("any");
            ss << (ofAny ? S("if (b instanceof TYPE_DICT_ALIAS) {\n") : S("if (\".dictionary\" in b) {\n"));
            ss << S("const d = <") << held << S(">b;\nconst r: TYPE_IFACE_ALIAS = { ");
            for (auto [index, field] : enumerate(dictionaryFields))
            {
                auto name = nameInGeneratedString(field.first);
                // a field of an object type of numbers, strings and booleans (`inner: { x: number }`): an object of them,
                // each read from the dictionary JSON.parse made for it - cast whole, it was "the value is not an object of
                // type '{x:number}'" (#1939)
                auto primitiveName = [](mlir::Type type) -> std::string {
                    return isa<mlir_ts::NumberType>(type) ? "number"
                         : isa<mlir_ts::StringType>(type) ? "string"
                         : isa<mlir_ts::BooleanType>(type) ? "boolean" : "";
                };
                // (an object type is a reference to a tuple, `!ts.object<!ts.tuple<...>>`)
                auto fieldStorage = field.second;
                if (auto referenceType = dyn_cast<mlir_ts::ObjectType>(fieldStorage))
                {
                    fieldStorage = mth.convertConstTupleTypeToTupleType(referenceType.getStorageType());
                }

                auto objectType = dyn_cast_or_null<mlir_ts::TupleType>(fieldStorage);
                auto ofPrimitives = objectType && objectType.size() > 0 && llvm::all_of(objectType.getFields(), [&](auto &inner) {
                    return isa_and_nonnull<mlir::StringAttr>(inner.id) && !primitiveName(inner.type).empty();
                });
                if (ofPrimitives)
                {
                    ss << S("\"") << name << S("\": { ");
                    for (auto &inner : objectType.getFields())
                    {
                        auto innerName = nameInGeneratedString(mlir::cast<mlir::StringAttr>(inner.id).getValue().str());
                        ss << S("\"") << innerName << S("\": <") << convertUTF8toWide(primitiveName(inner.type)) << S(">(<") << held << S(">d[\"")
                           << name << S("\"])[\"") << innerName << S("\"], ");
                    }

                    ss << S("}, ");
                    continue;
                }

                ss << S("\"") << name << S("\": <TYPE_FIELD_ALIAS") << index << S(">d[\"") << name << S("\"], ");
            }

            ss << S("};\nreturn <TInterface>r;\n}\n");
        }

        ss << S("throw \"Can't cast from any: the class object has no vtable for interface '")
           << nameInGeneratedString(interfaceInfo->fullName) << S("'\";\n}\n");

        ss << S("if (typeof a == 'interface') {\nconst i = <TYPE_ANY_INTERFACE_ALIAS>b;\n");
        for (auto [index, _] : enumerate(implementers))
        {
            ss << S("if (i instanceof TYPE_INST_ALIAS") << index << S(") return <TYPE_INST_ALIAS") << index << S(">i;\n");
        }

        for (auto [index, other] : enumerate(others))
        {
            ss << S("if (i instanceof TYPE_OTHER_ALIAS") << index << S(") ");
            throwNotImplemented(ss, other->fullName);
        }

        ss << S("}\n");

        // an object literal, boxed as it is: no vtable can be found for it here, and its block read as the interface's
        // pair called garbage. Of an interface of fields only, an object of them, each read from it by name (#1818)
        if (fromFields)
        {
            ss << S("if (typeof a == 'object' || typeof a == 'tuple') {\n");
            for (auto &functionField : functionFields)
            {
                auto name = nameInGeneratedString(functionField);
                ss << S("if (typeof b[\"") << name << S("\"] != \"undefined\") throw \"Can't cast from any: the function '") << name
                   << S("' of an object literal can't be given to interface '") << nameInGeneratedString(interfaceInfo->fullName) << S("'\";\n");
            }

            ss << S("const r: TYPE_IFACE_ALIAS = { ");
            for (auto [index, field] : enumerate(dictionaryFields))
            {
                auto name = nameInGeneratedString(field.first);
                ss << S("\"") << name << S("\": <TYPE_FIELD_ALIAS") << index << S(">b[\"") << name << S("\"], ");
            }

            ss << S("};\nreturn <TInterface>r;\n}\n");
        }

        ss << S("if (typeof a == 'object' || typeof a == 'tuple') throw \"Can't cast from any: an object literal has no vtable for interface '")
           << nameInGeneratedString(interfaceInfo->fullName) << S("'\";\n");
        // null and undefined have a box of their own under the counting models, not the null pair
        ss << S("if (typeof a == 'null' || typeof a == 'undefined') {\nconst n: TYPE_ANY_INTERFACE_ALIAS | null = null;\nreturn <TInterface>n;\n}\n");
        // (the value was made for an interface not known here: the object it holds is asked for this one's members, #2928)
        ss << S("return __seen_as<TInterface>(<TYPE_ANY_INTERFACE_ALIAS>a);\n}\n");

        auto src = ss.str();

        // see castPrimitiveTypeFromAny: the call site is the location until the call below instantiates
        // the function
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;

        if (mlir::failed(parsePartialStatements(src)))
        {
            assert(false);
            return mlir::failure();
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);

        assert(funcResult);

        GenContext funcCallGenContext(genContext);
        // (the cast's receiver is not what the body's reads are for: `d["id"]` of the dictionary was read as the
        // interface, #1804)
        funcCallGenContext.receiverType = mlir::Type();
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", interfaceType);
        for (auto [index, classInfo] : enumerate(implementers))
        {
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_INST_ALIAS" + std::to_string(index), classInfo->classType);
        }

        for (auto [index, classInfo] : enumerate(others))
        {
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_OTHER_ALIAS" + std::to_string(index), classInfo->classType);
        }

        if (dictionaryClassType)
        {
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_DICT_ALIAS", dictionaryClassType);
        }

        if (fromFields)
        {
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_IFACE_ALIAS", interfaceType);
            for (auto [index, field] : enumerate(dictionaryFields))
            {
                funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_FIELD_ALIAS" + std::to_string(index), field.second);
            }
        }

        // see castPrimitiveTypeFromAny: any interface type reads an interface value out of the box
        funcCallGenContext.typeAliasMap.insert(
            {"TYPE_ANY_INTERFACE_ALIAS",
             mlir_ts::InterfaceType::get(builder.getContext(), mlir::FlatSymbolRefAttr::get(builder.getContext(), ".any_interface"))});

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(value);

        NodeFactory nf(NodeFactoryFlags::None);
        auto result = mlirGenCallExpression(
            location,
            funcResult,
            {
                nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
            },
            operands,
            funcCallGenContext);

        if (!late && !genContext.allowPartialResolve && !genContext.dummyRun && result && V(result))
        {
            if (auto callee = calleeOfCall(V(result)); !callee.empty())
            {
                anyToInterfaceCasts.push_back({theModule.getOperation(), interfaceType, interfaceInfo, callee.str(),
                                               implementers.size()});
            }
        }

        return result;
    }

    // `any` to a tuple (an object type, `<{ n: number }>x`). The box holds its value's kind: a tuple is
    // read out of it, and anything else - a class object, a number - throws. It was read as the tuple's
    // layout whatever it held (`(<{ f: F }>x).f = g` with a class object in `x` wrote over its vtable).
    // `___check_tuple` only asks the box (it keeps nothing of it); the read after it is the raw one it
    // was. A tuple of other fields throws too: its descriptor's layout id is not the type's
    // (ts.IsTupleOfLayout) - `{ n: 5 }` holds an s32, which was read as a number.
    ValueOrLogicalResult MLIRGenImpl::castAnyToTuple(mlir::Location location, mlir::Type type, mlir::Value value,
                                                     const GenContext &genContext)
    {
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = ".check_tuple";

        // the message names the type
        removeGenericFunctionMap(funcName);

        stringstream ss;
        ss << S("function __check_tuple<T>(a: any, sameLayout: boolean) {\n");
        ss << S("if (typeof a != 'tuple') throw \"Can't cast from any: the value is not an object of type '")
           << nameInGeneratedString(to_print(type)) << S("'\";\n");
        ss << S("if (!sameLayout) throw \"Can't cast from any: the object's fields are not those of type '")
           << nameInGeneratedString(to_print(type)) << S("'\";\n}\n");

        auto src = ss.str();

        // see castPrimitiveTypeFromAny: the call site is the location until the call below instantiates
        // the function
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;

        if (mlir::failed(parsePartialStatements(src)))
        {
            assert(false);
            return mlir::failure();
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);

        assert(funcResult);

        GenContext funcCallGenContext(genContext);
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", type);

        // asked before the call: every box's tag has a descriptor, a tuple's or not
        SmallVector<mlir::Value, 4> operands;
        operands.push_back(value);
        operands.push_back(builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(type)));

        NodeFactory nf(NodeFactoryFlags::None);
        auto checked = mlirGenCallExpression(
            location,
            funcResult,
            {
                nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
            },
            operands,
            funcCallGenContext);
        EXIT_IF_FAILED(checked)

        return V(builder.create<mlir_ts::CastOp>(location, type, value));
    }

    // `any` to an object type with number fields (`<{ code: number }>a`): an object literal boxed as it is holds the s32
    // of an integer it was written with (`{ code: 7 }`), a layout of its own, and the cast threw "the object's fields
    // are not those of type". Each layout with s32 in place of some of the number fields (three of them at most) is
    // read as itself and converted, as the literal given to the type is. Anything else is castAnyToTuple's, and so is
    // every cast under -mm=own.
    ValueOrLogicalResult MLIRGenImpl::castAnyToTupleOfNumbers(mlir::Location location, mlir::Type type, mlir::Value value,
                                                              const GenContext &genContext)
    {
        auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
        SmallVector<unsigned> numberFields;
        if (tupleType)
        {
            for (auto [index, field] : enumerate(tupleType.getFields()))
            {
                if (isa<mlir_ts::NumberType>(field.type))
                {
                    numberFields.push_back(index);
                }
            }
        }

        // (not under -mm=own: each layout is a cast of the `any` of its own, and -mm=own takes a named `any` cast to a
        // tuple more than once for a second reference of its box - `const c = <T>a; const d = <T>a` is refused as well)
        // A tuple that holds nothing on the heap (numbers, booleans) is read out of the box as a value, under -mm=own too:
        // no reference of it is taken)
        if (numberFields.empty() || numberFields.size() > 3
            || (compileOptions.memoryModel == MemoryModelOwn && mth.ownsHeapMemory(location, type)))
        {
            return castAnyToTuple(location, type, value, genContext);
        }

        // the type's own layout first: it is the one a value of the type has
        SmallVector<mlir::Type> layouts{type};
        auto s32Type = builder.getIntegerType(32, true);
        for (unsigned mask = 1; mask < (1u << numberFields.size()); ++mask)
        {
            SmallVector<mlir_ts::FieldInfo> fields(tupleType.getFields().begin(), tupleType.getFields().end());
            for (auto [bit, fieldIndex] : enumerate(numberFields))
            {
                if (mask & (1u << bit))
                {
                    fields[fieldIndex].type = s32Type;
                }
            }

            layouts.push_back(getTupleType(fields));
        }

        std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index == layouts.size())
            {
                // none of them: the checked read, which says what the box holds
                return castAnyToTuple(location, type, value, genContext);
            }

            auto holds = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                    mlir::TypeAttr::get(layouts[index]));
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{type}, holds, true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            mlir::Value thenValue = builder.create<mlir_ts::CastOp>(location, layouts[index], value);
            if (index > 0)
            {
                auto converted = cast(location, type, thenValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(converted)
                thenValue = V(converted);
            }

            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{thenValue});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = castOf(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        return castOf(0);
    }

    // -mm=own: a TypeError where `mayBeRead` is false, but for null and an empty array, which is one of any type. (A helper only borrows
    // the value: cast here to ask its length, it had a second reference)
    mlir::LogicalResult MLIRGenImpl::mlirGenRefuseOtherLayout(mlir::Location location, mlir::Value value, mlir::Value mayBeRead,
                                                              const GenContext &genContext)
    {
        auto refused = callInspectHelper(location, "refuse_other_layout",
            "function __refuse_other_layout(__held: any, __mayBeRead: boolean, __isArray: boolean, __isNull: boolean): boolean {\n"
            "    if (!__mayBeRead && !__isNull && !(__isArray && (<string[]>__held).length == 0)) "
            + throwTypeErrorSource("what the value of type any holds is not laid out as the type it is cast to") + "\n"
            "    return true;\n"
            "}\n", {value, mayBeRead, holdsArray(location, value), anyHoldsNull(location, value)}, genContext);
        return refused.failed_or_no_value() ? mlir::failure() : mlir::success();
    }

    // `any` to an array of tuples, arrays or unions, laid out by their own types: the array the box holds where it is of the
    // type itself, else - `const a: any = [["k", 1], ["l", 2]]` is an array of arrays of a union, `[[1, 2]]` one of int[]s -
    // one made of its elements, each read as the type's. They were read as the type's, whatever they are: 0, NaN, a crash
    // (#2754). `asItIs`: the array read as it is
    ValueOrLogicalResult MLIRGenImpl::castAnyToArrayByElements(mlir::Location location, mlir_ts::ArrayType arrayType, mlir::Value value,
                                                               std::function<ValueOrLogicalResult()> asItIs, const GenContext &genContext)
    {
        auto isOfType = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(arrayType));
        return conditionalValue(location, isOfType, asItIs, [&](mlir::Type) -> ValueOrLogicalResult {
            return conditionalValue(location, holdsArray(location, value),
                [&]() -> ValueOrLogicalResult {
                    // (the elements are values of their own, which may hold boxes again)
                    MLIRValueGuard<bool> boxesGuard(castingAnyHoldingBoxes);
                    castingAnyHoldingBoxes = false;
                    MLIRValueGuard<bool> checkedGuard(castingAnyOfArrayChecked);
                    castingAnyOfArrayChecked = false;
                    auto boxes = cast(location, getArrayType(getAnyType()), value, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(boxes)
                    return cast(location, arrayType, V(boxes), genContext);
                },
                [&](mlir::Type) { return asItIs(); });
        });
    }

    // `any` to an array of strings, numbers, booleans or tuples (`<[string, string][]>a`), where the box may hold an array of
    // other elements: its elements were read as the type's, whatever they are, and garbage came out (#2199). Rows of one type
    // (`string[][]`) given for tuples of it are made those tuples; an array of any other of these elements is a TypeError. None
    // where no such mix is known
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToArrayChecked(mlir::Location location, mlir_ts::ArrayType arrayType,
                                                                           mlir::Value value, const GenContext &genContext)
    {
        auto elementType = arrayType.getElementType();
        auto s32Type = mlir::Type(builder.getIntegerType(32, true));
        SmallVector<mlir::Type> primitives{getStringType(), getNumberType(), s32Type, getBooleanType()};
        auto tupleType = dyn_cast<mlir_ts::TupleType>(elementType);
        auto isPrimitive = isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType>(elementType);
        if (!isPrimitive
            && !(tupleType && tupleType.size() > 0 && llvm::all_of(tupleType.getFields(), [](auto &field) { return !field.id && !field.isRest; })))
        {
            return std::nullopt;
        }

        auto holds = [&](mlir::Type type) -> mlir::Value {
            return builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(type));
        };

        // the row's type each field of the tuple can be read from
        SmallVector<mlir::Type> rows;
        SmallVector<mlir::Type> wrong;
        for (auto primitive : primitives)
        {
            if (isPrimitive)
            {
                // (an int[] is read as a number[] by the cast itself)
                if (primitive != elementType && !(primitive == s32Type && isa<mlir_ts::NumberType>(elementType)))
                {
                    wrong.push_back(getArrayType(primitive));
                }

                wrong.push_back(getArrayType(getArrayType(primitive)));
                continue;
            }

            wrong.push_back(getArrayType(primitive));
            auto fits = llvm::all_of(tupleType.getFields(), [&](auto &field) {
                return field.type == primitive || (primitive == s32Type && isa<mlir_ts::NumberType>(field.type));
            });
            (fits && compileOptions.memoryModel != MemoryModelOwn ? rows : wrong).push_back(getArrayType(getArrayType(primitive)));
        }

        // (one test after another: the first that holds says so)
        mlir::Value isWrong;
        for (auto type : wrong)
        {
            auto holdsIt = holds(type);
            isWrong = isWrong ? mlir::Value(builder.create<mlir_ts::ArithmeticBinaryOp>(location, getBooleanType(),
                                    builder.getI32IntegerAttr((int)SyntaxKind::BarToken), isWrong, holdsIt))
                              : holdsIt;
        }

        auto refused = callInspectHelper(location, "refuse_wrong_array",
            "function __refuse_wrong_array<TWrong>(__wrong: TWrong): boolean {\n"
            "    if (__wrong) " + throwTypeErrorSource("the elements of the array in the value of type any are not of the type it is cast to") + "\n"
            "    return true;\n"
            "}\n", {isWrong}, genContext);
        if (refused.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index == rows.size())
            {
                auto asItIs = [&]() -> ValueOrLogicalResult {
                    MLIRValueGuard<bool> guard(castingAnyOfArrayChecked);
                    castingAnyOfArrayChecked = true;
                    return cast(location, arrayType, value, genContext);
                };
                if (!tupleType || compileOptions.memoryModel == MemoryModelOwn || isInHelperSource(location, genContext))
                {
                    return asItIs();
                }

                return castAnyToArrayByElements(location, arrayType, value, asItIs, genContext);
            }

            return conditionalValue(location, holds(rows[index]),
                [&]() -> ValueOrLogicalResult {
                    mlir::Value rowValues = builder.create<mlir_ts::CastOp>(location, rows[index], value);
                    auto name = "tuples_of_rows_" + std::to_string(MLIRHelper::hashOfType(elementType));
                    std::string elements;
                    for (auto position = 0u; position < tupleType.size(); position++)
                    {
                        elements += (position ? ", __row[" : "__row[") + std::to_string(position) + "]";
                    }

                    GenContext helperGenContext(genContext);
                    helperGenContext.receiverType = mlir::Type();
                    helperGenContext.inspectArguments = false;
                    auto funcRef = ensureSourceHelper(location, name,
                        "function __" + name + "<TRow, TTuple>(__rows: TRow[][]): TTuple[] {\n"
                        "    const __result: TTuple[] = [];\n"
                        "    for (const __row of __rows) { const __tuple: TTuple = [" + elements + "]; __result.push(__tuple); }\n"
                        "    return __result;\n"
                        "}\n", helperGenContext);
                    if (!funcRef)
                    {
                        return mlir::failure();
                    }

                    helperGenContext.typeAliasMap.insert_or_assign(".ROW_T", mlir::cast<mlir_ts::ArrayType>(
                        mlir::cast<mlir_ts::ArrayType>(rows[index]).getElementType()).getElementType());
                    helperGenContext.typeAliasMap.insert_or_assign(".TUPLE_T", elementType);
                    NodeFactory nf(NodeFactoryFlags::None);
                    SmallVector<mlir::Value, 4> operands{rowValues};
                    return mlirGenCallExpression(location, funcRef,
                        {nf.createTypeReferenceNode(nf.createIdentifier(S(".ROW_T")).as<Node>()),
                         nf.createTypeReferenceNode(nf.createIdentifier(S(".TUPLE_T")).as<Node>())}, operands, helperGenContext);
                },
                [&](mlir::Type) { return castOf(index + 1); });
        };

        return castOf(0);
    }

    // castAnyToUnionOfTuples of a box that may hold what JSON.parse makes of an object; none where the union or the memory
    // model is not one a dictionary is read as
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyDictionaryToUnionOfTuples(
        mlir::Location location, mlir_ts::UnionType unionType, mlir::Value value, const GenContext &genContext)
    {
        auto members = unionType.getTypes();
        if (castingAnyNotDictionary || genContext.allowPartialResolve || compileOptions.memoryModel == MemoryModelOwn
            || isInHelperSource(location, genContext) || !getGenericClassInfoByFullName("ObjectDictionary"))
        {
            return std::nullopt;
        }

        std::string conditions;
        std::string anyShape;
        for (auto [index, member] : enumerate(members))
        {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
            auto storage = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
            if (!storage || storage.size() == 0
                || !llvm::all_of(storage.getFields(), [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); }))
            {
                return std::nullopt;
            }

            // the literals first: they say which member it is, a field left out or not
            std::string literals;
            std::string present;
            for (auto &field : storage.getFields())
            {
                auto read = "d[\"" + wstos(nameInGeneratedString(mlir::cast<mlir::StringAttr>(field.id).getValue())) + "\"]";
                auto literal = dyn_cast<mlir_ts::LiteralType>(field.type);
                auto text = literal ? dyn_cast<mlir::StringAttr>(literal.getValue()) : mlir::StringAttr();
                if (text)
                {
                    literals += " && " + read + " === \"" + wstos(nameInGeneratedString(text.getValue())) + "\"";
                }
                else if (!isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(field.type))
                {
                    present += " && " + read + " !== undefined";
                }
            }

            auto number = std::to_string(index);
            conditions += "if (true" + literals + present + ") return " + number + ";\n";
            if (!literals.empty())
            {
                anyShape += "if (true" + literals + ") return " + number + ";\n";
            }
        }

        auto name = "shape_of_dictionary_" + std::to_string(MLIRHelper::hashOfType(unionType));
        auto source = "function __" + name + "(__v: any): number {\n"
                      "if (!(__v instanceof ObjectDictionary)) return -1;\n"
                      "const d = <ObjectDictionary<any>>__v;\n" + conditions + anyShape +
                      "return " + std::to_string(members.size() - 1) + ";\n}\n";
        auto shape = callInspectHelper(location, name, source, {value}, genContext);
        if (shape.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto isShape = [&](int index) -> mlir::Value {
            auto number = builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(index));
            return builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                                            builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken),
                                                            V(shape), number);
        };

        std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index == members.size())
            {
                MLIRValueGuard<bool> guard(castingAnyNotDictionary);
                castingAnyNotDictionary = true;
                return castAnyToUnionOfTuples(location, unionType, value, genContext);
            }

            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{unionType}, isShape(index), true);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto memberValue = cast(location, members[index], value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(memberValue)
            auto inUnion = cast(location, unionType, V(memberValue), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(inUnion)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(inUnion)});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = castOf(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});
            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        return castOf(0);
    }

    // `any` to a union with interfaces in it, each member told by a string literal field of one name (`type E = { k: "num";
    // v: number } | { k: "neg"; e: E }`, whose recursive members are interfaces): the member whose literal the box's field
    // is. There was no such cast ("'ts.Cast' op type ['!ts.any'] can't be stored", #2185). None under -mm=own, where a
    // field of an `any` is not read by its name
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToUnionOfInterfaces(
        mlir::Location location, mlir_ts::UnionType unionType, mlir::Value value, const GenContext &genContext)
    {
        SmallVector<mlir::Type> members(unionType.getTypes().begin(), unionType.getTypes().end());
        if (compileOptions.memoryModel == MemoryModelOwn || genContext.allowPartialResolve || members.size() < 2
            || llvm::none_of(members, [](mlir::Type member) { return isa<mlir_ts::InterfaceType>(member); }))
        {
            return std::nullopt;
        }

        // the string literal fields of each member (`k: "add" | "mul"` is one of two, #2749)
        SmallVector<llvm::StringMap<SmallVector<std::string>>> literals;
        for (auto member : members)
        {
            llvm::StringMap<SmallVector<std::string>> ofMember;
            auto add = [&](mlir::Attribute id, mlir::Type fieldType) {
                auto name = dyn_cast_or_null<mlir::StringAttr>(id);
                if (!name || !fieldType)
                {
                    return;
                }

                SmallVector<mlir::Type> types{fieldType};
                if (auto fieldUnion = dyn_cast<mlir_ts::UnionType>(fieldType))
                {
                    types.assign(fieldUnion.getTypes().begin(), fieldUnion.getTypes().end());
                }

                SmallVector<std::string> texts;
                for (auto type : types)
                {
                    auto literal = dyn_cast<mlir_ts::LiteralType>(type);
                    auto text = literal ? dyn_cast<mlir::StringAttr>(literal.getValue()) : mlir::StringAttr();
                    if (!text)
                    {
                        return;
                    }

                    texts.push_back(text.getValue().str());
                }

                ofMember[name.getValue()] = std::move(texts);
            };

            if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(member))
            {
                std::function<void(InterfaceInfo::TypePtr)> addFields = [&](InterfaceInfo::TypePtr info) {
                    if (!info)
                    {
                        return;
                    }

                    for (auto &field : info->fields)
                    {
                        add(field.id, field.type);
                    }

                    for (auto &extent : info->extends)
                    {
                        addFields(std::get<1>(extent));
                    }
                };
                addFields(getInterfaceInfoByFullName(interfaceType.getName().getValue()));
            }
            else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(member))
            {
                if (auto storage = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
                {
                    for (auto &field : storage.getFields())
                    {
                        add(field.id, field.type);
                    }
                }
            }

            literals.push_back(std::move(ofMember));
        }

        // the field that has another literal in every member
        std::string tag;
        for (auto &candidate : literals.front())
        {
            llvm::StringSet<> texts;
            if (llvm::all_of(literals, [&](auto &ofMember) {
                    auto found = ofMember.find(candidate.first());
                    return found != ofMember.end()
                        && llvm::all_of(found->second, [&](auto &text) { return texts.insert(text).second; });
                })
                && (tag.empty() || candidate.first() < tag))
            {
                tag = candidate.first().str();
            }
        }

        if (tag.empty())
        {
            return std::nullopt;
        }

        auto text = callInspectHelper(location, "text_field_of_any",
            "function __text_field_of_any<TTextFieldOfAny>(__v: TTextFieldOfAny, __k: string): string {\n"
            "    const __f = __v[__k];\n"
            "    if (typeof __f == 'string') return <string>__f;\n"
            "    return \"\";\n"
            "}\n",
            {value, builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(tag))}, genContext);
        if (text.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
            auto asMember = [&]() -> ValueOrLogicalResult {
                auto memberValue = cast(location, members[index], value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(memberValue)
                return cast(location, unionType, V(memberValue), genContext);
            };

            // (what is no member's is read as the last one, whose cast says what is wrong)
            if (index + 1 == members.size())
            {
                return asMember();
            }

            auto &ofMember = literals[index][tag];
            std::function<ValueOrLogicalResult(size_t)> ifOneFrom = [&](size_t which) -> ValueOrLogicalResult {
                auto literal = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(ofMember[which]));
                auto isMember = builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), V(text), literal,
                                                                         builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
                return conditionalValue(location, isMember, asMember, [&](mlir::Type) {
                    return which + 1 < ofMember.size() ? ifOneFrom(which + 1) : castOf(index + 1);
                });
            };
            return ifOneFrom(0);
        };

        return castOf(0);
    }

    ValueOrLogicalResult MLIRGenImpl::castAnyToUnionOfTuples(mlir::Location location, mlir_ts::UnionType unionType,
                                                             mlir::Value value, const GenContext &genContext)
    {
        auto members = unionType.getTypes();

        // a box of a dictionary (`JSON.parse(t) as { kind: "c"; r: number } | { kind: "s"; w: number }`): the member whose
        // literal fields its entries are and whose other fields it has, read as an object of that member alone is
        // (castAnyToObjectOfTuple) - it was read as the last one's tuple, and refused (#2121)
        if (auto fromDictionary = castAnyDictionaryToUnionOfTuples(location, unionType, value, genContext))
        {
            return *fromDictionary;
        }

        // (a member of an object type, object-literal references: a box of the object is the object, a box of a tuple
        // is read as its tuple and made an object)
        auto asMember = [&](mlir::Type member) -> ValueOrLogicalResult {
            mlir::Value memberValue = builder.create<mlir_ts::CastOp>(location, objectTypesAsTuples(member), value);
            if (member != memberValue.getType())
            {
                CAST(memberValue, location, member, memberValue, genContext);
            }

            return cast(location, unionType, memberValue, genContext);
        };

        // `then` where the box holds an object of the member's type, `otherwise` where it does not
        auto ifObjectOf = [&](mlir::Type member, std::function<ValueOrLogicalResult()> otherwise) -> ValueOrLogicalResult {
            if (!isa<mlir_ts::ObjectType>(member))
            {
                return otherwise();
            }

            auto holdsObject = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(member));
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{unionType}, holdsObject, true);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto objectValue = builder.create<mlir_ts::CastOp>(location, member, value);
            auto inUnion = cast(location, unionType, objectValue, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(inUnion)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(inUnion)});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = otherwise();
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        std::function<ValueOrLogicalResult(size_t)> castOf;
        std::function<ValueOrLogicalResult(size_t)> castOfTuple = [&](size_t index) -> ValueOrLogicalResult {
            if (index + 1 == members.size())
            {
                auto checked = castAnyToTuple(location, objectTypesAsTuples(members[index]), value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(checked)
                mlir::Value memberValue = V(checked);
                if (members[index] != memberValue.getType())
                {
                    CAST(memberValue, location, members[index], memberValue, genContext);
                }

                return cast(location, unionType, memberValue, genContext);
            }

            auto holds = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                    mlir::TypeAttr::get(objectTypesAsTuples(members[index])));
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{unionType}, holds, true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto thenValue = asMember(members[index]);
            EXIT_IF_FAILED_OR_NO_VALUE(thenValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = castOf(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        castOf = [&](size_t index) -> ValueOrLogicalResult {
            return ifObjectOf(members[index], [&]() { return castOfTuple(index); });
        };

        return castOf(0);
    }

    // `any` to an object type with optional fields, `{ v: string; c?: number }`: an object made without one of them is of
    // another layout, and was refused (#2178). An object that has every field that is not optional is read by its keys, an
    // object of the type made of them. Anything else is castAnyToObjectOfTupleOtherwise's, and so is every cast under
    // -mm=own, where an `any` is not read by keys
    ValueOrLogicalResult MLIRGenImpl::castAnyToObjectByFields(mlir::Location location, mlir_ts::ObjectType objectType,
                                                              mlir::Value value, const GenContext &genContext)
    {
        auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
        if (!storageTuple || compileOptions.memoryModel == MemoryModelOwn || genContext.allowPartialResolve
            || isInHelperSource(location, genContext)
            || storageTuple.size() == 0
            || !llvm::all_of(storageTuple.getFields(), [&](auto &field) {
                   return isa_and_nonnull<mlir::StringAttr>(field.id) && !mth.isAnyFunctionType(mth.stripOptionalType(field.type));
               }))
        {
            return castAnyToObjectOfTupleOtherwise(location, objectType, value, genContext);
        }

        auto keyOf = [](const mlir_ts::FieldInfo &field) {
            return "\"" + wstos(nameInGeneratedString(mlir::cast<mlir::StringAttr>(field.id).getValue())) + "\"";
        };

        std::string conditions;
        for (auto &field : storageTuple.getFields())
        {
            // (`l?: any` is an `any`, which undefined is one of, #2753)
            if (!isa<mlir_ts::OptionalType, mlir_ts::AnyType, mlir_ts::UnknownType>(field.type))
            {
                conditions += " && " + keyOf(field) + " in __v";
            }
        }

        // (a dictionary of any values too, `Record<string, string>` in an unknown: its keys adapter says it is one. One of `any`
        // is read by castAnyToObjectOfTuple. Not a class's object: the type made of its fields would be a copy, #3058)
        auto name = "has_fields_" + std::to_string(MLIRHelper::hashOfType(objectType));
        auto has = callInspectHelper(location, name,
            "function __" + name + "<THasFields>(__v: THasFields): boolean {\n"
            "    const __t = typeof __v;\n"
            "    return (__t == 'object' || __t == 'tuple' || (__t == 'class' && \".dictionary\" in __v))" + conditions + ";\n"
            "}\n", {value}, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(has)

        return conditionalValue(location, V(has),
            [&]() -> ValueOrLogicalResult {
                SmallVector<mlir::Value> fields;
                for (auto &field : storageTuple.getFields())
                {
                    auto key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), mlir::cast<mlir::StringAttr>(field.id));
                    auto entry = callInspectHelper(location, "field_of_any",
                        "function __field_of_any<TFieldOfAny>(__v: TFieldOfAny, __k: string): any {\n"
                        "    return __v[__k];\n"
                        "}\n", {value, key}, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(entry)
                    auto fieldValue = cast(location, field.type, V(entry), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                    fields.push_back(V(fieldValue));
                }

                return cast(location, objectType, ownTupleOfFields(location, storageTuple, fields), genContext);
            },
            [&](mlir::Type) -> ValueOrLogicalResult {
                return castAnyToObjectOfTupleOtherwise(location, objectType, value, genContext);
            });
    }

    // `any` to an object type over a tuple (object-literal references): the box says "tuple" for a literal boxed as a
    // value, read as the type's tuple (checked, castAnyToTupleOfNumbers) and made an object; anything else is the
    // object's own box, read as the object as before
    ValueOrLogicalResult MLIRGenImpl::castAnyToObjectOfTuple(mlir::Location location, mlir_ts::ObjectType objectType,
                                                             mlir::Value value, const GenContext &genContext)
    {
        // a box of a dictionary (what JSON.parse makes of an object, `JSON.parse(t) as { x: number }[]`'s elements): the
        // object made of its entries by the type's field names, each read as its field's type - as an interface is read
        // from one (castAnyToInterface, #1804). It was read as the type's tuple and refused (#1886). Under -mm=own only
        // for fields of numbers, booleans and strings, each read out of its entry as a value: it threw "the value is not
        // an object of type" for every JSON.parse object (#2061)
        auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
        auto valueField = [&](const mlir_ts::FieldInfo &field) {
            auto fieldType = mth.stripLiteralType(field.type);
            return isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::StringType, mlir::IntegerType, mlir::FloatType>(fieldType);
        };
        if (storageTuple && storageTuple.size() > 0 && !castingAnyNotDictionary && !genContext.allowPartialResolve
            && (compileOptions.memoryModel != MemoryModelOwn || llvm::all_of(storageTuple.getFields(), valueField))
            && !isInHelperSource(location, genContext)
            && llvm::all_of(storageTuple.getFields(), [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); })
            && getGenericClassInfoByFullName("ObjectDictionary"))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<TypeNode> typeArguments;
            typeArguments.push_back(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>());
            auto dictionaryTypeNode = nf.createTypeReferenceNode(nf.createIdentifier(S("ObjectDictionary")).as<Node>(), typeArguments);
            // (in a context of its own, as castAnyToInterface makes it)
            GenContext dictionaryGenContext{};
            auto dictionaryClassType = dyn_cast_or_null<mlir_ts::ClassType>(getType(dictionaryTypeNode, dictionaryGenContext));
            if (dictionaryClassType)
            {
                auto holds = anyHoldsInstanceOf(location, dictionaryClassType, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(holds)
                auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{objectType}, V(holds), true);

                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                auto dictionary = cast(location, dictionaryClassType, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(dictionary)
                SmallVector<mlir::Value> fields;
                for (auto &field : storageTuple.getFields())
                {
                    auto getMethod = mlirGenPropertyAccessExpression(location, V(dictionary), "get", false, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(getMethod)
                    SmallVector<mlir::Value, 4> operands;
                    operands.push_back(builder.create<mlir_ts::ConstantOp>(location, getStringType(),
                                                                           mlir::cast<mlir::StringAttr>(field.id)));
                    auto entry = mlirGenCallExpression(location, V(getMethod), {}, operands, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(entry)
                    auto fieldValue = cast(location, field.type, V(entry), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                    fields.push_back(V(fieldValue));
                }

                auto made = cast(location, objectType, ownTupleOfFields(location, storageTuple, fields), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(made)
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(made)});

                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                ValueOrLogicalResult otherwise = mlir::failure();
                {
                    MLIRValueGuard<bool> guard(castingAnyNotDictionary);
                    castingAnyNotDictionary = true;
                    otherwise = castAnyToObjectOfTuple(location, objectType, value, genContext);
                }

                EXIT_IF_FAILED_OR_NO_VALUE(otherwise)
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(otherwise)});
                builder.setInsertionPointAfter(ifOp);
                return V(ifOp.getResults().front());
            }
        }

        // (a nested object's fields are asked again)
        MLIRValueGuard<bool> notDictionaryGuard(castingAnyNotDictionary);
        castingAnyNotDictionary = false;

        // a box of an object of the type (its layout id says so, TypeOfOpHelper::layoutIdOf) is the object; anything
        // else is read as the type's tuple, checked - a class object, a number, a tuple of other fields throw
        mlir::Value holdsObject = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                            mlir::TypeAttr::get(objectType));
        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{objectType}, holdsObject, true);

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        mlir::Value sameValue = builder.create<mlir_ts::CastOp>(location, objectType, value);
        // (under -mm=own the box's object stays the box's: a copy of it, which the value given it owns - USER RULING
        // 2026-12-12, own copies where a second holder would be needed, as before object-literal references; the other
        // branch reads a copy already)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            if (auto copied = ownCopyObject(location, sameValue))
            {
                sameValue.getDefiningOp()->setAttr(OWN_COPIED_OUT_ATTR_NAME, builder.getUnitAttr());
                emitWarning(location) << TSLANG_CODE(20374) << "" << "Cloned object is used: -mm=own copies the object the 'any' holds";
                sameValue = copied;
            }
        }
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{sameValue});

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());

        // ...or a box of an object of the type's fields with some of its numbers s32 (`const o = { x: 1, y: 2.5 }` boxed,
        // read as `{ x: number; y: number }`: a literal keeps s32 fields, USER RULING 2026-12-12): that object, its fields
        // converted. Each mix of s32 and number fields is a layout of its own, up to three number fields (as
        // castAnyToTupleOfNumbers reads a tuple); past three, only all of them s32
        SmallVector<mlir_ts::ObjectType> intLayouts;
        if (auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
        {
            SmallVector<unsigned> numberFields;
            for (auto [index, field] : llvm::enumerate(storageTuple.getFields()))
            {
                if (isa<mlir_ts::NumberType>(field.type))
                {
                    numberFields.push_back(index);
                }
            }

            auto s32Type = builder.getIntegerType(32, true);
            auto all = (1u << numberFields.size()) - 1;
            for (unsigned mask = numberFields.size() > 3 ? all : 1; !numberFields.empty() && mask <= all; ++mask)
            {
                SmallVector<mlir_ts::FieldInfo> fields(storageTuple.getFields().begin(), storageTuple.getFields().end());
                for (auto [bit, fieldIndex] : llvm::enumerate(numberFields))
                {
                    if (mask & (1u << bit))
                    {
                        fields[fieldIndex].type = s32Type;
                    }
                }

                intLayouts.push_back(mlir_ts::ObjectType::get(mlir_ts::TupleType::get(builder.getContext(), fields)));
            }
        }

        std::function<ValueOrLogicalResult(size_t)> fromLayout = [&](size_t index) -> ValueOrLogicalResult {
            if (index == intLayouts.size())
            {
                return castAnyToObjectByFields(location, objectType, value, genContext);
            }

            auto intObjectType = intLayouts[index];
            mlir::Value holdsIntObject = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                                   mlir::TypeAttr::get(intObjectType));
            auto intIfOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{objectType}, holdsIntObject, true);
            builder.setInsertionPointToStart(&intIfOp.getThenRegion().front());
            auto intObject = builder.create<mlir_ts::CastOp>(location, intObjectType, value);
            mlir::Value converted;
            // (under -mm=own a copy of the box's object, its numbers converted: see the branch above)
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                if ((converted = ownCopyObject(location, intObject, 0, objectType)))
                {
                    intObject->setAttr(OWN_COPIED_OUT_ATTR_NAME, builder.getUnitAttr());
                }
            }

            if (!converted)
            {
                auto result = cast(location, objectType, intObject, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                converted = V(result);
            }

            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{converted});
            builder.setInsertionPointToStart(&intIfOp.getElseRegion().front());
            auto otherwise = fromLayout(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(otherwise)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(otherwise)});
            builder.setInsertionPointAfter(intIfOp);
            return V(intIfOp.getResults().front());
        };

        auto otherwise = fromLayout(0);
        EXIT_IF_FAILED_OR_NO_VALUE(otherwise)
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(otherwise)});
        builder.setInsertionPointAfter(ifOp);
        return V(ifOp.getResults().front());
    }

    // castAnyToObjectOfTuple's last way: the box read as the type's tuple (or a literal's layout of it), checked
    ValueOrLogicalResult MLIRGenImpl::castAnyToObjectOfTupleOtherwise(mlir::Location location, mlir_ts::ObjectType objectType,
                                                                      mlir::Value value, const GenContext &genContext)
    {
        // (a literal boxed as a value has its nested literals as tuples too: `{ p: { n: 5 }, s: "x" }` read as
        // `{ p: { n: number }; s: string }`, whose `p` is an object - read as the literal's layout, and converted)
        auto storageType = objectType.getStorageType();
        auto literalLayout = nestedObjectTypesAsTuples(storageType);
        auto readAs = [&](mlir::Type layout) -> ValueOrLogicalResult {
            auto tupleValue = castAnyToTupleOfNumbers(location, layout, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(tupleValue)
            // (under -mm=own a tuple of the box holding strings or objects is the box's: its fields copied out, the
            // strings and the objects copied - USER RULING 2026-12-12, own copies where a second holder would be needed)
            auto *tupleCast = V(tupleValue).getDefiningOp();
            auto layoutTuple = dyn_cast<mlir_ts::TupleType>(layout);
            if (compileOptions.memoryModel == MemoryModelOwn && layoutTuple && isa_and_nonnull<mlir_ts::CastOp>(tupleCast)
                && isa<mlir_ts::AnyType>(tupleCast->getOperand(0).getType()) && mth.ownsHeapMemory(location, layoutTuple)
                && ownCanCopyFields(location, layoutTuple, layoutTuple))
            {
                tupleCast->setAttr(OWN_COPIED_OUT_ATTR_NAME, builder.getUnitAttr());
                auto whole = V(tupleValue);
                auto fields = ownCopyFields(location, layoutTuple, layoutTuple, [&](unsigned index, mlir::Type type) -> mlir::Value {
                    return builder.create<mlir_ts::ExtractPropertyOp>(location, type, whole,
                                                                      builder.getDenseI64ArrayAttr({(int64_t)index}));
                });
                tupleValue = V(ownTupleOfFields(location, layoutTuple, fields));
            }

            return cast(location, objectType, V(tupleValue), genContext);
        };

        ValueOrLogicalResult objectValue = mlir::failure();
        // (not under -mm=own: a literal given for `any` there is an object, its nested literals objects too)
        if (literalLayout == storageType || compileOptions.memoryModel == MemoryModelOwn)
        {
            objectValue = readAs(storageType);
        }
        else
        {
            mlir::Value holdsLiteral = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value,
                                                                                 mlir::TypeAttr::get(literalLayout));
            auto literalIfOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{objectType}, holdsLiteral, true);
            builder.setInsertionPointToStart(&literalIfOp.getThenRegion().front());
            auto fromLiteral = readAs(literalLayout);
            EXIT_IF_FAILED_OR_NO_VALUE(fromLiteral)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(fromLiteral)});
            builder.setInsertionPointToStart(&literalIfOp.getElseRegion().front());
            auto fromTuple = readAs(storageType);
            EXIT_IF_FAILED_OR_NO_VALUE(fromTuple)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(fromTuple)});
            builder.setInsertionPointAfter(literalIfOp);
            objectValue = V(literalIfOp.getResults().front());
        }

        return objectValue;
    }

    // Whether a T of `type` and one of `otherType` are held differently in an object of a generic class: a `string |
    // undefined` beside its flag, a `string | number` beside its tag, a number and an integer. Such an object can't be
    // read as the other. (Not for `any`, whose own message says more)
    bool MLIRGenImpl::isHeldDifferently(mlir::Location location, mlir::Type type, mlir::Type otherType)
    {
        if (!type || !otherType || type == otherType || mth.isGenericType(type) || mth.isGenericType(otherType))
        {
            return false;
        }

        // what a value is held as; none where that is one pointer, whatever it points to
        std::function<mlir::Type(mlir::Type)> heldAs = [&](mlir::Type valueType) -> mlir::Type {
            valueType = mth.stripLiteralType(valueType);
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(valueType))
            {
                auto held = heldAs(optionalType.getElementType());
                return mlir_ts::OptionalType::get(held ? held : mlir::Type(getOpaqueType()));
            }

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(valueType))
            {
                mlir::Type baseType;
                return mth.isUnionTypeNeedsTag(location, unionType, baseType) || !baseType ? valueType : heldAs(baseType);
            }

            return isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(valueType)
                ? valueType : mlir::Type();
        };

        return heldAs(type) != heldAs(otherType);
    }

    // `Object.fromEntries(pairs)` of `[string, string | undefined][]` given as a `Record<string, string>`, or the other way: a
    // new dictionary, as an array of them is a new array. Its entries were read as they are not held: a wrong value, or a
    // crash. An entry that is undefined is left out where the result's value type has none, and reads as undefined there
    ValueOrLogicalResult MLIRGenImpl::castDictionaryHeldDifferently(mlir::Location location, mlir_ts::ClassType classType,
                                                                    mlir::Value value, const GenContext &genContext)
    {
        auto elementType = dictionaryValueTypeOf(classType, genContext);
        NodeFactory nf(NodeFactoryFlags::None);

        // (under -mm=own a string entry is the source's: the new dictionary gets one of its own)
        auto copiesString = compileOptions.memoryModel == MemoryModelOwn && isa<mlir_ts::StringType>(mth.stripLiteralType(elementType));
        removeGenericFunctionMap(".dictionary_converted");
        auto src = stows(std::string("function __dictionary_converted<T, TSource>(source: TSource) {\n"
                         "const result = new TYPE_DICT_RESULT_ALIAS();\n"
                         "for (const key in source) { const entry = source[key]; ")
                         + (isa<mlir_ts::OptionalType>(elementType) ? "result[key] = entry;"
                            : copiesString ? "if (entry !== undefined) result[key] = <T>(\"\" + entry);"
                                           : "if (entry !== undefined) result[key] = <T>entry;")
                         + " }\nreturn result;\n}\n");
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;
        if (mlir::failed(parsePartialStatements(src)))
        {
            return mlir::failure();
        }

        auto funcResult = resolveIdentifier(location, ".dictionary_converted", genContext);
        if (!funcResult)
        {
            return mlir::failure();
        }

        GenContext funcCallGenContext(genContext);
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", elementType);
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_SOURCE", value.getType());
        funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_DICT_RESULT_ALIAS", classType);
        SmallVector<mlir::Value, 4> operands{value};
        auto made = mlirGenCallExpression(location, funcResult,
                                          {nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
                                           nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_SOURCE")).as<Node>())},
                                          operands, funcCallGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(made)
        mlir::Value madeValue = V(made);
        if (madeValue.getType() != classType)
        {
            madeValue = builder.create<mlir_ts::CastOp>(location, classType, madeValue);
        }

        return madeValue;
    }

    // Whether the box `value` holds an object of the class: every class's box says "class", and `instanceof` tells them
    // apart. False for a class's box holding no object. Made of a generated function, as castPrimitiveTypeFromAny's.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToRetypedDictionary(mlir::Location location, mlir_ts::ClassType classType,
                                                                               mlir::Value value, const GenContext &genContext, bool objectsToo)
    {
        // (not while its helper is read: reading it generated this cast again, and again)
        if (isInHelperSource(location, genContext) || makingRetypedDictionary)
        {
            return std::nullopt;
        }

        MLIRValueGuard<bool> makingGuard(makingRetypedDictionary);
        makingRetypedDictionary = true;

        // its value type, by the name of the class's type parameter (instantiatedDictionaryType)
        auto classInfo = dictionaryClassInfoOf(classType, genContext);
        auto genericClassInfo = classInfo ? getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME) : GenericClassInfo::TypePtr();
        if (!genericClassInfo || genericClassInfo->typeParams.size() != 1)
        {
            return std::nullopt;
        }

        auto found = classInfo->typeParamsWithArgs.find(genericClassInfo->typeParams.front()->getName());
        auto elementType = found != classInfo->typeParamsWithArgs.end() ? std::get<1>(found->getValue()) : mlir::Type();
        if (!elementType)
        {
            return std::nullopt;
        }

        // under -mm=own the new dictionary is owned and the box's own one - a Record boxed as itself - a borrow of the
        // box, which one result cannot be ("a value that borrows a call's result cannot be stored"): there the box's own
        // one is copied too, which only a dictionary of values can be (#2064)
        auto copiesOwn = compileOptions.memoryModel == MemoryModelOwn;
        // (a string entry is a borrow of the source dictionary's: -mm=own stores a new string made of it)
        auto copiesString = false;
        if (copiesOwn)
        {
            MLIRTypeHelper mth(builder.getContext(), compileOptions);
            auto valueType = mth.stripLiteralType(elementType);
            copiesString = isa<mlir_ts::StringType>(valueType);
            if (!isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::StringType, mlir::IntegerType, mlir::FloatType>(valueType))
            {
                return std::nullopt;
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto anyDictionaryType = dyn_cast_or_null<mlir_ts::ClassType>(getObjectDictionaryType(location, getAnyType(), genContext));
        // (a box of a dictionary of `any` is one: only an object is made into another)
        auto isOfAny = isa<mlir_ts::AnyType, mlir_ts::UnknownType>(elementType) || anyDictionaryType == classType;
        if (!anyDictionaryType || (isOfAny && (copiesOwn || !objectsToo)))
        {
            return std::nullopt;
        }

        // `__dictionary_retyped` makes a dictionary of T from the box's ObjectDictionary<any>, `__dictionary_copied`
        // (-mm=own's) one from the box's own dictionary of T
        // (the dictionary types by aliases the call sets, as castAnyToInterface's: written out, `ObjectDictionary<T>`
        // was resolved where the source was read, T unknown, and the compiler crashed)
        auto makeHelper = [&](StringRef name, StringRef sourceAlias) -> mlir::Value {
            removeGenericFunctionMap(("." + name).str());
            auto src = stows(("function __" + name + "<T>(box: any) {\n"
                          "const source = <" + sourceAlias + ">box;\n"
                          "const result = new TYPE_DICT_RESULT_ALIAS();\n"
                          "for (const key in source) { const entry = source[key]; if (entry !== undefined) result[key] = <T>" +
                          (copiesString ? "(\"\" + entry)" : "entry") + "; }\n"
                          "return result;\n}\n").str());
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(src)))
            {
                return mlir::Value();
            }

            return resolveIdentifier(location, ("." + name).str(), genContext);
        };

        auto needsRetyped = copiesOwn || !objectsToo;
        auto funcResult = needsRetyped ? makeHelper("dictionary_retyped", "TYPE_DICT_ANY_ALIAS")
                                       : makeHelper("dictionary_of_object", "any");
        auto copyResult = copiesOwn ? makeHelper("dictionary_copied", "TYPE_DICT_RESULT_ALIAS") : mlir::Value();
        if (!funcResult || (copiesOwn && !copyResult))
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto callHelper = [&](mlir::Value helper) -> mlir::Value {
            GenContext funcCallGenContext(genContext);
            funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", elementType);
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_DICT_ANY_ALIAS", anyDictionaryType);
            funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_DICT_RESULT_ALIAS", classType);
            SmallVector<mlir::Value, 4> operands{value};
            auto made = mlirGenCallExpression(location, helper,
                                              {nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>())},
                                              operands, funcCallGenContext);
            if (!made || !V(made))
            {
                return mlir::Value();
            }

            mlir::Value madeValue = V(made);
            if (madeValue.getType() != classType)
            {
                madeValue = builder.create<mlir_ts::CastOp>(location, classType, madeValue);
            }

            return madeValue;
        };

        // `f(v)` of an `f(o: Record<string, any>)` and a `v: any` holding `{ a: 1 }`: a dictionary of the object's fields. It
        // was unboxed as the dictionary it is not, and threw "Can't cast from any type" (#2338)
        if (!needsRetyped)
        {
            auto isObject = callInspectHelper(location, "holds_object",
                "function __holds_object<THoldsObject>(__v: THoldsObject): boolean {\n"
                "    const __t = typeof __v;\n"
                "    return __t == 'object' || __t == 'tuple' || __t == 'array';\n"
                "}\n", value, genContext);
            if (isObject.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            return conditionalValue(location, V(isObject),
                [&]() -> ValueOrLogicalResult {
                    auto made = callHelper(funcResult);
                    return made ? ValueOrLogicalResult(made) : ValueOrLogicalResult(mlir::failure());
                },
                [&](mlir::Type) -> ValueOrLogicalResult {
                    makingRetypedDictionary = false;
                    auto retyped = castAnyToRetypedDictionary(location, classType, value, genContext, false);
                    makingRetypedDictionary = true;
                    return retyped ? *retyped : castPrimitiveTypeFromAny(location, classType, value, genContext);
                });
        }

        auto holds = anyHoldsInstanceOf(location, anyDictionaryType, value, genContext);
        if (!holds || !V(holds))
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{classType}, V(holds), true);
        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        {
            auto madeValue = callHelper(funcResult);
            if (!madeValue)
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{madeValue});
        }

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        {
            mlir::Value same;
            if (copiesOwn)
            {
                same = callHelper(copyResult);
            }
            else
            {
                // ...or one of values that may be undefined given where they may not, or the other way: a `string | undefined` and
                // a string are not held alike (a match's `groups`, #2391)
                auto optionalType = dyn_cast<mlir_ts::OptionalType>(elementType);
                auto bareType = mth.stripLiteralType(optionalType ? optionalType.getElementType() : elementType);
                // (not under -mm=own, where the new one and the one lent have no one owner: it throws there)
                auto otherType = compileOptions.memoryModel != MemoryModelOwn
                        && isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType>(bareType)
                    ? dyn_cast_or_null<mlir_ts::ClassType>(getObjectDictionaryType(
                          location, optionalType ? bareType : mlir::Type(mlir_ts::OptionalType::get(bareType)), genContext))
                    : mlir_ts::ClassType();
                auto unboxedAsIs = [&]() { return castPrimitiveTypeFromAny(location, classType, value, genContext); };
                auto holdsOther = otherType ? anyHoldsInstanceOf(location, otherType, value, genContext) : ValueOrLogicalResult(mlir::Value());
                auto unboxed = !holdsOther || !V(holdsOther) ? unboxedAsIs()
                    : conditionalValue(location, V(holdsOther),
                          [&]() -> ValueOrLogicalResult {
                              auto other = castPrimitiveTypeFromAny(location, otherType, value, genContext);
                              EXIT_IF_FAILED_OR_NO_VALUE(other)
                              return castDictionaryHeldDifferently(location, classType, V(other), genContext);
                          },
                          [&](mlir::Type) -> ValueOrLogicalResult { return unboxedAsIs(); });
                if (unboxed)
                {
                    same = V(unboxed);
                }
            }

            if (!same)
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{same});
        }

        builder.setInsertionPointAfter(ifOp);
        return ValueOrLogicalResult(V(ifOp.getResults().front()));
    }

    ValueOrLogicalResult MLIRGenImpl::anyHoldsInstanceOf(mlir::Location location, mlir_ts::ClassType classType, mlir::Value value,
                                                         const GenContext &genContext)
    {
        auto funcName = ".any_holds_class";
        removeGenericFunctionMap(funcName);

        // (`b` is `a` before `typeof` narrowed it; an interface's box holds an object behind it: castPrimitiveTypeFromAny)
        auto src = S("function __any_holds_class<T>(a: any) : boolean {\nconst b = a;\n"
                     "if (typeof a == 'class') {\n"
                     "if ((<Opaque>a) === null) return false;\n"
                     "if (a instanceof TYPE_INST_ALIAS0) return true;\n"
                     "} else if (typeof a == 'interface') { const i = <TYPE_ANY_INTERFACE_ALIAS>b;\n"
                     "if (i instanceof TYPE_INST_ALIAS0) return true;\n"
                     "}\nreturn false;\n}\n");

        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;

        if (mlir::failed(parsePartialStatements(src)))
        {
            assert(false);
            return mlir::failure();
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);

        assert(funcResult);

        GenContext funcCallGenContext(genContext);
        funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", classType);
        funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_INST_ALIAS0", classType);
        funcCallGenContext.typeAliasMap.insert(
            {"TYPE_ANY_INTERFACE_ALIAS",
             mlir_ts::InterfaceType::get(builder.getContext(), mlir::FlatSymbolRefAttr::get(builder.getContext(), ".any_interface"))});

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(value);

        NodeFactory nf(NodeFactoryFlags::None);
        return mlirGenCallExpression(
            location,
            funcResult,
            {
                nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
            },
            operands,
            funcCallGenContext);
    }

    // the library's dictionary, `Record<string, T>`
    static bool isDictionaryClass(mlir::Type type)
    {
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        return classType && classType.getName().getValue().starts_with("ObjectDictionary<");
    }

    // a member that holds values of a type alias that holds itself: `Json[]`, `{ [k: string]: Json }`
    static bool holdsRecursiveAlias(mlir::Type type)
    {
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            return isa<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement());
        }

        return isDictionaryClass(type) && mlir::cast<mlir_ts::ClassType>(type).getName().getValue().contains("recursive_alias<");
    }

    // `any` to a union whose members the box's tag tells apart (`number | string | null`), or, for several classes,
    // `instanceof` (`L | R`, #1522): each member tested in turn, the last read as its member (castPrimitiveTypeFromAny
    // throws there if the box holds another). Several object shapes (`{ a: number } | { b: string } | null`) are one
    // member here, told apart by their layouts (castAnyToUnionOfTuples). No value (std::nullopt) for a union two other
    // members of which share a tag, or with a member no tag names.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToUnionOfPrimitives(mlir::Location location, mlir_ts::UnionType unionType,
                                                                                mlir::Value value, const GenContext &genContext)
    {
        // a union with no tag of its own (`N | null`, one pointer) is what a plain cast makes, unchecked, as before
        mlir::Type actualType;
        if (!mth.isUnionTypeNeedsTag(location, unionType, actualType))
        {
            return std::nullopt;
        }

        SmallVector<AnyUnionMember> members;
        llvm::StringSet<> tags;
        if (!membersOfUnionFromAny(unionType, members, tags))
        {
            return std::nullopt;
        }

        auto isClass = [](mlir::Type type) { return isa<mlir_ts::ClassType>(type); };
        auto severalClasses = llvm::count_if(unionType.getTypes(), isClass) > 1;

        auto asMember = [&](size_t index) -> ValueOrLogicalResult {
            auto member = members[index].first;
            mlir::Value memberValue;
            if (isa<mlir_ts::NullType>(member))
            {
                memberValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            }
            else if (isa<mlir_ts::UndefinedType>(member))
            {
                memberValue = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
            }
            else if (auto shapes = dyn_cast<mlir_ts::UnionType>(member))
            {
                auto result = castAnyToUnionOfTuples(location, shapes, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                memberValue = V(result);
            }
            else if (auto objectMember = dyn_cast<mlir_ts::ObjectType>(member))
            {
                auto result = castAnyToObjectOfTuple(location, objectMember, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                memberValue = V(result);
            }
            else if (isa<mlir_ts::TupleType>(member))
            {
                // (as a plain cast to it: it takes the array JSON.parse makes of `["x",1]` too, #2677)
                auto result = llvm::is_contained(members[index].second, "array")
                    ? cast(location, member, value, genContext)
                    : castAnyToTuple(location, member, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                memberValue = V(result);
            }
            // (an array and a dictionary as a plain cast to one reads the box: JSON.parse's hold boxes, #2107)
            else if (isa<mlir_ts::InterfaceType, mlir_ts::ArrayType>(member) || isDictionaryClass(member) || mth.isAnyFunctionType(member))
            {
                auto result = cast(location, member, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                memberValue = V(result);
            }
            else
            {
                auto result = castPrimitiveTypeFromAny(location, member, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                memberValue = V(result);

                // a class's box may hold a null (`c ? new P() : null` is a P): given as a `P | null`, the union's
                // null is what it holds then, not a P with no object (`v === null` was false)
                if (isa<mlir_ts::ClassType>(member) && tags.count("null"))
                {
                    auto nullableResult = cast(location, getUnionType(location, member, getNullType()), memberValue, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(nullableResult)
                    memberValue = V(nullableResult);
                }
            }

            return cast(location, unionType, memberValue, genContext);
        };

        auto holdsMember = [&](size_t index) -> mlir::Value {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(members[index].first); classType && severalClasses)
            {
                auto result = anyHoldsInstanceOf(location, classType, value, genContext);
                return result.failed_or_no_value() ? mlir::Value() : V(result);
            }

            mlir::Value holds;
            for (auto &tag : members[index].second)
            {
                auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), value);
                auto tagValue = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(tag));
                mlir::Value same = builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), typeOfValue, tagValue,
                                                                           builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
                holds = holds ? builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                                                         builder.getI32IntegerAttr((int)SyntaxKind::BarBarToken), holds, same)
                                    .getResult()
                              : same;
            }

            return holds;
        };

        std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index + 1 == members.size())
            {
                return asMember(index);
            }

            auto holds = holdsMember(index);
            if (!holds)
            {
                return mlir::failure();
            }

            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{unionType}, holds, true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto thenValue = asMember(index);
            EXIT_IF_FAILED_OR_NO_VALUE(thenValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = castOf(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        return castOf(0);
    }

    mlir::Value MLIRGenImpl::anyHoldsNull(mlir::Location location, mlir::Value value)
    {
        auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), value);
        auto nullText = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("null"));
        return builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), typeOfValue, nullText,
                                                        builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
    }

    // `any` to a `T | null` (`{ v: any } | null`, `I | null`, `number | null`): null, or the box read as a T is. A plain cast took what the box holds for a T, unchecked: a shape of another layout, an interface and a
    // function were read out of garbage, and null was a number that is not null. No value (std::nullopt) for another union
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToNullable(mlir::Location location, mlir_ts::UnionType unionType,
                                                                       mlir::Value value, const GenContext &genContext)
    {
        if (llvm::none_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::NullType>))
        {
            return std::nullopt;
        }

        // (with a tag of its own, `number | null`, `[number, string] | null`: the one other member)
        mlir::Type storedType;
        if (mth.isUnionTypeNeedsTag(location, unionType, storedType))
        {
            if (unionType.getTypes().size() != 2)
            {
                return std::nullopt;
            }

            storedType = *llvm::find_if_not(unionType.getTypes(), llvm::IsaPred<mlir_ts::NullType>);
        }
        // (-mm=own: a value moved out of the box in one branch has a second reference to it. A null box is read as the null
        // pointer such a type holds; what a class or an object type is given is asked first, by a helper that borrows it)
        else if (compileOptions.memoryModel == MemoryModelOwn)
        {
            auto heldType = mth.stripOptionalType(storedType);
            if (genContext.allowPartialResolve || isInHelperSource(location, genContext) || !isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::ArrayType>(heldType))
            {
                return std::nullopt;
            }

            // (an object or an array laid out in another way cannot be made one of the type in a branch, as it is where no
            // null is: refused, it was read as it lay)
            if (!isa<mlir_ts::ClassType>(heldType))
            {
                mlir::Value isOfType = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(heldType));
                if (mlir::failed(mlirGenRefuseOtherLayout(location, value, isOfType, genContext)))
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                return std::nullopt;
            }

            GenContext helperGenContext(genContext);
            helperGenContext.receiverType = mlir::Type();
            helperGenContext.inspectArguments = false;
            auto funcRef = ensureSourceHelper(location, "check_held",
                "function __check_held<THeld>(__box: any, __isNull: boolean): boolean {\n"
                "    if (__isNull) return true;\n"
                "    const __held = <THeld>__box;\n"
                "    return __held != null;\n"
                "}\n", helperGenContext);
            if (!funcRef)
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            helperGenContext.typeAliasMap.insert_or_assign(".HELD_T", heldType);
            NodeFactory nf(NodeFactoryFlags::None);
            SmallVector<mlir::Value, 4> operands{value, anyHoldsNull(location, value)};
            auto checked = mlirGenCallExpression(location, funcRef,
                {nf.createTypeReferenceNode(nf.createIdentifier(S(".HELD_T")).as<Node>())}, operands, helperGenContext);
            if (checked.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            return std::nullopt;
        }

        auto elementType = mth.stripOptionalType(storedType);
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::UnionType, mlir_ts::NullType, mlir_ts::UndefinedType>(elementType))
        {
            return std::nullopt;
        }

        return conditionalValue(location, anyHoldsNull(location, value),
            [&]() -> ValueOrLogicalResult {
                mlir::Value nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                return cast(location, unionType, nullValue, genContext);
            },
            [&](mlir::Type) -> ValueOrLogicalResult {
                auto element = cast(location, elementType, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(element)
                return cast(location, unionType, V(element), genContext);
            });
    }

    // whether `any` is cast to the union (castFromAny): the casts there, asked before anything is generated
    bool MLIRGenImpl::canCastAnyToUnion(mlir::Location location, mlir_ts::UnionType unionType)
    {
        mlir::Type actualType;
        if (!mth.isUnionTypeNeedsTag(location, unionType, actualType)
            || llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(member); })
            || llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return isa<mlir_ts::TupleType>(objectTypesAsTuples(member)); }))
        {
            return true;
        }

        if (isRecursiveUnionFromAny(unionType))
        {
            return true;
        }

        SmallVector<AnyUnionMember> members;
        llvm::StringSet<> tags;
        return membersOfUnionFromAny(unionType, members, tags);
    }

    // a union alias that holds itself in an array of it, in a dictionary of it or both, and is not read from a box in any
    // other way: what castAnyToRecursiveUnion reads
    bool MLIRGenImpl::isRecursiveUnionFromAny(mlir_ts::UnionType unionType)
    {
        auto arrays = 0;
        auto dictionaries = 0;
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            return false;
        }

        for (auto member : unionType.getTypes())
        {
            if (!holdsRecursiveAlias(member))
            {
                // (told from the dictionary by nothing its tag says)
                if (!isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::NullType, mlir_ts::UndefinedType,
                         mlir::IntegerType, mlir::FloatType>(member) && !mth.isAnyFunctionType(member))
                {
                    return false;
                }

                continue;
            }

            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(member))
            {
                if (arrayType.getElementType() != unionType)
                {
                    return false;
                }

                arrays++;
                continue;
            }

            // (named by the alias it holds: `ObjectDictionary<!ts.recursive_alias<"Json">>`)
            dictionaries++;
        }

        return arrays + dictionaries > 0 && arrays < 2 && dictionaries < 2;
    }

    // `JSON.parse(t) as Json` of `type Json = string | number | null | Json[] | { [k: string]: Json }` (#2108): a function made
    // for it calls itself for each element and each entry - the cast written out where it is would hold itself without end
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToRecursiveUnion(mlir::Location location, mlir_ts::UnionType unionType,
                                                                             mlir::Value value, const GenContext &genContext)
    {
        if (!isRecursiveUnionFromAny(unionType))
        {
            return std::nullopt;
        }

        mlir::Type arrayMember;
        mlir::Type dictionaryMember;
        SmallVector<mlir::Type> rest;
        for (auto member : unionType.getTypes())
        {
            (!holdsRecursiveAlias(member) ? rest.emplace_back() : isa<mlir_ts::ArrayType>(member) ? arrayMember : dictionaryMember) = member;
        }

        auto name = std::string("any_to_recursive") + (arrayMember ? "_a" : "") + (dictionaryMember ? "_d" : "") + (rest.empty() ? "" : "_r");
        std::string params = "TRecursiveSelf";
        params += arrayMember ? ", TRecursiveArray" : "";
        params += rest.empty() ? "" : ", TRecursiveRest";
        auto self = "__" + name + "<" + params + ">";
        auto source = "function " + self + "(__value: any): TRecursiveSelf {\n"
                      "    const __box = __value;\n" +
                      std::string(!arrayMember ? "" :
                      "    if (typeof __value == 'array') {\n"
                      "        const __items: TRecursiveArray = [];\n"
                      "        let __index = 0;\n"
                      "        for (const __key in __box) { __items.push(" + self + "(__box[__index])); __index++; }\n"
                      "        return __items;\n"
                      "    }\n") +
                      (!dictionaryMember ? "" :
                      "    if (typeof __value == 'class' || typeof __value == 'object' || typeof __value == 'tuple') {\n"
                      "        const __entries = new TYPE_RECURSIVE_DICT_ALIAS();\n"
                      "        for (const __name in __box) { __entries[__name] = " + self + "(__box[__name]); }\n"
                      "        return __entries;\n"
                      "    }\n") +
                      (rest.empty() ? "    " + throwTypeErrorSource("the value of type any is not of the type it is cast to") + "\n"
                                    : std::string("    return <TRecursiveRest>__box;\n")) +
                      "}\n";
        auto helper = ensureSourceHelper(location, name, source, genContext);
        if (!helper)
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext helperGenContext(genContext);
        NodeArray<TypeNode> typeArguments;
        auto addTypeArgument = [&](const std::string &alias, mlir::Type argument) {
            helperGenContext.typeAliasMap.insert_or_assign(alias, argument);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
        };
        addTypeArgument(".RECURSIVE_SELF", unionType);
        if (arrayMember)
        {
            addTypeArgument(".RECURSIVE_ARRAY", arrayMember);
        }

        if (!rest.empty())
        {
            addTypeArgument(".RECURSIVE_REST", rest.size() == 1 ? rest.front() : getUnionType(rest));
        }

        if (dictionaryMember)
        {
            helperGenContext.typeAliasMap.insert_or_assign("TYPE_RECURSIVE_DICT_ALIAS", dictionaryMember);
        }

        SmallVector<mlir::Value, 4> operands{value};
        return mlirGenCallExpression(location, helper, typeArguments, operands, helperGenContext);
    }

    // the members of castAnyToUnionOfPrimitives, in the order they are tested; false for a union it does not read
    bool MLIRGenImpl::membersOfUnionFromAny(mlir_ts::UnionType unionType, SmallVector<AnyUnionMember> &members, llvm::StringSet<> &tags)
    {
        TypeOfOpHelper toh(builder);
        auto isNumeric = [](mlir::Type type) { return isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(type); };
        auto numericMembers = llvm::count_if(unionType.getTypes(), isNumeric);

        // each member and the tags of the boxes it is read from: the box of a number may say "s32" or "f64" (a literal
        // boxed as it is), which the unboxing converts, so the only numeric member of a union takes every numeric tag
        auto isClass = [](mlir::Type type) { return isa<mlir_ts::ClassType>(type); };
        auto severalClasses = llvm::count_if(unionType.getTypes(), isClass) > 1;

        // several object shapes: one member, the union of them
        auto isShape = [&](mlir::Type type) { return isa<mlir_ts::TupleType>(objectTypesAsTuples(type)); };
        SmallVector<mlir::Type> shapes(llvm::make_filter_range(unionType.getTypes(), isShape));
        if (shapes.size() > 1)
        {
            tags.insert("object");
            tags.insert("tuple");
            members.push_back({mlir_ts::UnionType::get(builder.getContext(), shapes), SmallVector<std::string>{"object", "tuple"}});
        }

        for (auto member : unionType.getTypes())
        {
            if (shapes.size() > 1 && isShape(member))
            {
                continue;
            }

            if (auto classType = dyn_cast<mlir_ts::ClassType>(member); classType && severalClasses)
            {
                // (a @value or @cpp class has no `.instanceOf` to ask)
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (!classInfo || !classInfo->hasRTTI || classInfo->isValue || classInfo->isCppVTable)
                {
                    return false;
                }

                tags.insert("class");
                members.push_back({member, SmallVector<std::string>{"class"}});
                continue;
            }

            // (a tuple too, its box saying "tuple": `string | [string, string]`, read as a tuple is from a box)
            auto supported = isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::StringType, mlir_ts::BigIntType,
                                 mlir::IntegerType, mlir::FloatType, mlir_ts::ClassType, mlir_ts::NullType, mlir_ts::UndefinedType,
                                 mlir_ts::TupleType, mlir_ts::InterfaceType>(member)
                             // (a function, the only one: `number | (() => void)`)
                             || mth.isAnyFunctionType(member)
                             // (an array, the only one, and not of a type that holds itself: castAnyToRecursiveUnion)
                             || (isa<mlir_ts::ArrayType>(member) && !holdsRecursiveAlias(member));
            // (and an object type, object-literal references: its box says "object", or "tuple" for a literal boxed as
            // a value, both read by castAnyToObjectOfTuple)
            auto objectMember = dyn_cast<mlir_ts::ObjectType>(member);
            auto isObjectMember = objectMember && isa<mlir_ts::TupleType>(objectMember.getStorageType());
            auto tag = isObjectMember ? std::string("object") : supported ? mth.isAnyFunctionType(member) ? std::string("function") : toh.typeOfAsString(member) : std::string();
            if (tag.empty() || !tags.insert(tag).second)
            {
                return false;
            }

            SmallVector<std::string> memberTags{tag};
            if (isObjectMember)
            {
                if (!tags.insert("tuple").second)
                {
                    return false;
                }

                memberTags.push_back("tuple");
                // (what JSON.parse makes of an object, a dictionary, read by the type's fields: castAnyToObjectOfTuple)
                if (llvm::none_of(unionType.getTypes(), isClass))
                {
                    tags.insert("class");
                    memberTags.push_back("class");
                }
            }

            // a tuple of elements (`number | [string, number]`), where no member is an array: what JSON.parse makes of it is one
            if (isa<mlir_ts::TupleType>(member) && isTupleOfElements(member) && compileOptions.memoryModel != MemoryModelOwn
                && llvm::none_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::ArrayType>))
            {
                tags.insert("array");
                memberTags.push_back("array");
            }

            if (isNumeric(member) && numericMembers == 1)
            {
                memberTags = {"number", "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64",
                              "i8", "i16", "i32", "i64", "f16", "f32", "f64", "f128", "index"};
            }

            members.push_back({member, memberTags});
        }

        // null and undefined first: read as their member, they would be no test of the box at the end
        std::stable_partition(members.begin(), members.end(),
                              [](auto &member) { return isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member.first); });
        if (severalClasses)
        {
            // ...and the classes last: a class's box holding no object is of none of them, and is read as the last
            std::stable_partition(members.begin(), members.end(), [&](auto &member) { return !isClass(member.first); });
        }

        // an interface after them all (#1700): what is none of the others is read as it, as a plain cast to it reads the box
        // (an object of a class that implements it)
        std::stable_partition(members.begin(), members.end(), [](auto &member) { return !isa<mlir_ts::InterfaceType>(member.first); });

        if (members.empty() || isa<mlir_ts::NullType, mlir_ts::UndefinedType>(members.back().first))
        {
            return false;
        }

        return true;
    }

    bool MLIRGenImpl::castCompiles(mlir::Location location, mlir::Type from, mlir::Type to, const GenContext &genContext)
    {
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &) {});
        TempModuleScope tempModuleScope(*this);
        // (a vtable made here, of a class for an interface, goes with the scratch module: it is not to be found after, #2789)
        llvm::ScopedHashTableScope<StringRef, VariableDeclarationDOM::TypePtr> globalsScope(fullNameGlobalsMap);
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        GenContext evalGenContext(genContext);
        evalGenContext.allowPartialResolve = true;
        evalGenContext.funcOp = tempFuncOp;
        evalGenContext.postponedMessages = &postponedMessages;
        auto source = builder.create<mlir_ts::UndefOp>(location, from);
        auto result = cast(location, to, source, evalGenContext);
        if (result.failed() || !V(result))
        {
            return false;
        }

        // (a plain cast of one kind of object to another - a class to an array, an array to a class - is what is made when
        // no conversion is known: it is refused, or crashes, only when it is lowered)
        enum class Kind { Other, Array, Class, Tuple };
        auto kindOf = [](mlir::Type type) {
            return isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type) ? Kind::Array
                   : isa<mlir_ts::ClassType>(type)                        ? Kind::Class
                   : isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type) ? Kind::Tuple
                                                                          : Kind::Other;
        };
        auto castOp = V(result).getDefiningOp<mlir_ts::CastOp>();
        if (!castOp)
        {
            return true;
        }

        auto fromType = castOp.getIn().getType();
        auto kindFrom = kindOf(fromType);
        auto kindTo = kindOf(to);
        // (nor is a primitive or a function an array or an object, nor either of these the other: "cast from type number to
        // array type", or an array's pointer read as an object, #2431)
        auto isObject = isa<mlir_ts::ObjectType>(to);
        if ((kindTo == Kind::Array || isObject)
            && (mth.isAnyFunctionType(fromType) || (isObject ? kindFrom == Kind::Array : isa<mlir_ts::ObjectType>(fromType))
                || isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::TypePredicateType, mlir_ts::BigIntType, mlir_ts::SymbolType,
                       mlir_ts::StringType, mlir_ts::CharType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(fromType)))
        {
            return false;
        }

        // (nor is an object or an array a number: its address was, and -mm=own took it for handed over, #2434)
        if (isa<mlir_ts::NumberType, mlir_ts::BigIntType, mlir_ts::SymbolType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(to)
            && (kindFrom == Kind::Array || kindFrom == Kind::Tuple || isa<mlir_ts::ObjectType>(fromType)))
        {
            return false;
        }

        return kindFrom == Kind::Other || kindTo == Kind::Other || kindFrom == kindTo;
    }

    // `v as string` of a `(() => number) | string | null` (#2782): a function has no type of its own in the tag, so its union
    // is not told apart (isUnionToldApartByTag) - but the member asked for is. A TypeError when the union holds another
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castUnionWithFunctionToItsMember(mlir::Location location, mlir::Type type, mlir::Value value,
                                                                                      mlir_ts::UnionType unionType, const GenContext &genContext)
    {
        auto members = unionType.getTypes();
        mlir::Type baseType;
        if (!memberIsAsserted || !isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType>(type)
            || !llvm::is_contained(members, type)
            || llvm::none_of(members, [&](mlir::Type member) { return mth.isAnyFunctionType(member); })
            || !mth.isUnionTypeNeedsTag(location, unionType, baseType))
        {
            return std::nullopt;
        }

        MLIRValueGuard<bool> memberGuard(memberIsAsserted, false);
        auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), value);
        mlir::Value holds = builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(type));
        MLIRCodeLogicHelper mclh(builder, location, compileOptions);
        return mclh.conditionalValue(
            holds, [&]() { return ValueOrLogicalResult(builder.create<mlir_ts::GetValueFromUnionOp>(location, type, value)); },
            [&](mlir::Type) { return mlirGenThrowTypeError(location, type, "Can't cast from union type", genContext); });
    }

    // One or several of a union's members asked of it (`x as number[]` of a `number[] | Date`, `x as A | B` of an `A | B |
    // Date`): the one its tag names, given as it is. A member that can't be made one of them is none: a TypeError when the
    // union holds it, where the cast of every member made the whole refused, whatever the union held (#2394). Nothing
    // when every member can be cast: it is cast as any union is.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castUnionToItsMembers(mlir::Location location, mlir::Type type, mlir::Value value,
                                                                          const GenContext &genContext)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType());
        if (!unionType || unionType == type)
        {
            return std::nullopt;
        }

        if (auto asserted = castUnionWithFunctionToItsMember(location, type, value, unionType, genContext))
        {
            return *asserted;
        }

        auto targetUnion = dyn_cast<mlir_ts::UnionType>(type);
        auto isAsked = [&](mlir::Type member) {
            return member == type || (targetUnion && llvm::is_contained(targetUnion.getTypes(), member));
        };
        auto allThere = targetUnion ? llvm::all_of(targetUnion.getTypes(), [&](mlir::Type member) {
                                          return llvm::is_contained(unionType.getTypes(), member); })
                                    : llvm::is_contained(unionType.getTypes(), type);
        if (!allThere || !isUnionToldApartByTag(location, unionType, true))
        {
            return std::nullopt;
        }

        // (a tuple with fewer or more elements than the one asked is made it, what it lacks filled: USER RULING 2026-11-27,
        // below in castFromUnion)
        auto isOfElements = [&](mlir::Type member) {
            auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(member));
            return tupleType && tupleType.size() > 0 && llvm::all_of(tupleType.getFields(), [](auto &field) { return !field.id; });
        };
        auto isFilled = [&](mlir::Type member) { return member != type && isOfElements(type) && isOfElements(member); };
        if (isOfElements(type) && llvm::all_of(unionType.getTypes(), isOfElements))
        {
            return std::nullopt;
        }

        // (asserted, `v as string` of a `number | string | null`: null and a function are none either, #2782)
        auto isAsserted = valueIsAsserted || memberIsAsserted;
        MLIRValueGuard<bool> valueGuard(valueIsAsserted, false);
        llvm::SmallDenseSet<mlir::Type> others;
        auto hasOtherObject = false;
        for (auto member : unionType.getTypes())
        {
            // (a class instance is made of a literal's fields, castTupleToClass: a tuple's elements are no class's)
            auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(member));
            auto noClass = tupleType && isa<mlir_ts::ClassType>(type)
                && llvm::any_of(tupleType.getFields(), [](auto &field) { return !field.id; });
            // (nor is a list one of a few plain types, `e as string | number` of a `type Expr = number | string | Expr[]`, nor a
            // boolean, which a string can be made of, #3055)
            auto isOtherBoolean = isAsserted && isa<mlir_ts::BooleanType>(member);
            auto noPlain = targetUnion && (isa<mlir_ts::ArrayType>(member) || isOtherBoolean) && llvm::all_of(targetUnion.getTypes(), [&](mlir::Type target) {
                target = mth.stripLiteralType(target);
                return isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::BigIntType, mlir_ts::NullType,
                           mlir_ts::UndefinedType, mlir::IntegerType, mlir::FloatType>(target);
            });
            if (!isAsked(member) && !isFilled(member) && (noClass || noPlain || !castCompiles(location, member, type, genContext)))
            {
                others.insert(member);
                hasOtherObject |= isa<mlir_ts::ArrayType, mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType,
                                      mlir_ts::TupleType, mlir_ts::ConstTupleType>(member)
                    || isOtherBoolean
                    || (isAsserted && (isa<mlir_ts::NullType>(member) || mth.isAnyFunctionType(member)));
            }
        }

        if (!hasOtherObject)
        {
            return std::nullopt;
        }

        return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
            auto memberType = memberValue.getType();
            if (memberType == type)
            {
                return memberValue;
            }

            // (null and undefined are none of its other members, as in the function castFromUnion makes)
            if (!isAsked(memberType)
                && (others.contains(memberType) || isa<mlir_ts::NullType, mlir_ts::UndefinedType>(memberType)))
            {
                return mlirGenThrowTypeError(location, type, "Can't cast from union type", genContext);
            }

            if (isFilled(memberType))
            {
                SmallVector<mlir::Type> bothTypes{memberType, type};
                auto tuples = cast(location, getUnionType(bothTypes), memberValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(tuples)
                return cast(location, type, V(tuples), genContext);
            }

            return cast(location, type, memberValue, genContext);
        }, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenThrowTypeError(mlir::Location location, mlir::Type type, StringRef message,
                                                            const GenContext &genContext)
    {
        // (thrown by a function made for the message: a throw ends a block, which an expression's value can't be in)
        auto name = "throw_" + std::to_string(static_cast<uint32_t>(llvm::xxh3_64bits(message)));
        auto funcName = "." + name;
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows("function __" + name + "<T>(): void {\n" + throwTypeErrorSource(message) + "\n}\n"))))
            {
                return mlir::failure();
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext errorGenContext(genContext);
        errorGenContext.typeAliasMap.insert({".THROWN_T", getAnyType()});
        SmallVector<mlir::Value, 4> operands;
        auto result = mlirGenCallExpression(location, funcRef,
                                            {nf.createTypeReferenceNode(nf.createIdentifier(S(".THROWN_T")).as<Node>())}, operands,
                                            errorGenContext);
        EXIT_IF_FAILED(result)
        return V(builder.create<mlir_ts::DefaultOp>(location, type));
    }

    // A function has no text (docs/limitations.md): a union with one made a string names the function, as `${f}` does,
    // not the null beside it (#2782)
    mlir::LogicalResult MLIRGenImpl::verifyFunctionsAreNoText(mlir::Location location, mlir::Type type, mlir_ts::UnionType unionType)
    {
        if (isa<mlir_ts::StringType>(type))
        {
            for (auto member : unionType.getTypes())
            {
                if (mth.isAnyFunctionType(member))
                {
                    emitError(location) << TSLANG_CODE(20364) << "invalid cast from " << to_print(member) << " to " << to_print(type);
                    return mlir::failure();
                }
            }
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::castFromUnion(mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext)
    {
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType()))
        {
            if (auto member = castUnionToItsMembers(location, type, value, genContext))
            {
                return *member;
            }

            if (mlir::failed(verifyFunctionsAreNoText(location, type, unionType)))
            {
                return mlir::failure();
            }

            // a union of object shapes only, tested for truth (`if (u)`, the test of `u?.kind`): an object is true, and
            // null or undefined would be members of their own. (Shapes with the same fields merge into one below, which
            // is no union: the cast failed with nothing said - "failed statement".)
            if ((isa<mlir_ts::BooleanType>(type) || isa<mlir_ts::TypePredicateType>(type))
                && llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(member); }))
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(true)));
            }

            // a union of arrays given as an array (`number[] | s32[]`, a row of `[[0.5, 0], [0, 2]]` by USER RULING
            // 2026-12-01, given as `number[]`, #1941): the member the tag names, cast as an array of it is
            if (isa<mlir_ts::ArrayType>(type)
                && llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ArrayType>(member); })
                && isUnionToldApartByTag(location, unionType, true))
            {
                return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                    if (memberValue.getType() == type)
                    {
                        return memberValue;
                    }

                    return cast(location, type, memberValue, genContext);
                }, genContext);
            }

            // a list among other types said to be a list of some of its types (`e as string[]` of a `type Expr = number | string |
            // Expr[]`, #3055): the list is made one element by element, as an `Expr[]` is; anything else it holds is none, a
            // TypeError. The function made below took the one array for the other ("cast from array type ... is not supported")
            if (castIsAssertion && isa<mlir_ts::ArrayType>(type) && llvm::any_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::ArrayType>)
                && isUnionToldApartByTag(location, unionType, true))
            {
                MLIRValueGuard<bool> otherGuard(castIsAssertion, false);
                return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                    auto memberType = memberValue.getType();
                    if (memberType == type)
                    {
                        return memberValue;
                    }

                    auto isList = isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(memberType);
                    if (!isList && !(isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(memberType) && castCompiles(location, memberType, type, genContext)))
                    {
                        return mlirGenThrowTypeError(location, type, "Can't cast from union type", genContext);
                    }

                    MLIRValueGuard<bool> listGuard(castIsAssertion, isList);
                    return cast(location, type, memberValue, genContext);
                }, genContext);
            }

            // a dictionary among them made a string: the function made below would call the entry `toString` of it. And the J[]
            // of an alias that holds itself: the text of a J has the text of a J in it (which is refused below)
            auto memberText = isa<mlir_ts::StringType>(type) && llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                auto arrayType = dyn_cast<mlir_ts::ArrayType>(member);
                auto tupleType = dyn_cast<mlir_ts::TupleType>(member);
                return dictionaryClassInfoOf(member, genContext) != nullptr
                    || (arrayType && isa<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement()))
                    // (and its tuple's, `[string, Ast, Ast]`)
                    || (tupleType && llvm::any_of(tupleType.getFields(), [](auto &field) {
                           return !!MLIRTypeHelper::boxedAliasBody(field.type); }));
            });
            // ...and two arrays, `typeof` of which is "array" for both: the function made below read the first as the last
            // (`"" + [[1], ["a"]][0]`, #1676)
            memberText = memberText || (isa<mlir_ts::StringType>(type) && llvm::count_if(unionType.getTypes(), [](mlir::Type member) {
                return isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(member); }) > 1);
            // ...and a null among them (`"b" + x` of an `x: string | number | null`): its text is "null", where the function
            // made below cast the null to a string, which strict null checks refuse (#2053)
            // (only for `+` and a template literal, inTextConversion: given to a string, null stays refused)
            memberText = memberText || (inTextConversion && isa<mlir_ts::StringType>(type) && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                return isa<mlir_ts::NullType>(member); }));
            if (memberText && isUnionToldApartByTag(location, unionType, true))
            {
                return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                    if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(memberValue.getType()))
                    {
                        return V(builder.create<mlir_ts::ConstantOp>(location, type,
                            getStringAttr(isa<mlir_ts::NullType>(memberValue.getType()) ? NULL_NAME : UNDEFINED_NAME)));
                    }

                    return cast(location, type, memberValue, genContext);
                }, genContext);
            }

            if (auto normalizedUnion = dyn_cast<mlir_ts::UnionType>(mth.getUnionTypeWithMerge(location, unionType.getTypes())))
            {
                auto castKey = std::make_pair(value.getType(), type);
                if (!castsFromUnionInProgress.insert(castKey).second)
                {
                    emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to " << to_print(type) << " is not supported";
                    return mlir::failure();
                }

                auto releaseCastKey = llvm::make_scope_exit([&]() { castsFromUnionInProgress.erase(castKey); });

                // a union of object shapes (`{ valid; msg: string } | { valid }`, a `?:` of two literals) given to another
                // type (`{ valid; msg?: undefined } | { valid; msg: string }`): `typeof` says "tuple" for each, but
                // the tag's layout tells them apart - each member is tested for and cast as it is ("Cast from ... is
                // not supported")
                // (so are two that hold functions, objects of their fields, `const q = c ? { run: (a) => a } : { run: (a) => a + 1 }`,
                // given to an object type: the function made below took the object for the interface itself, #2901)
                auto toObject = isa<mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::TupleType>(mth.stripOptionalType(type));
                // (-mm=own: where a field is of another type, `k: 1` for a number, the object is copied, and the two would each
                // free what it holds: the locals its functions read)
                auto castByMember = [&](mlir::Type member) {
                    auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
                    return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(member)
                        || (toObject && objectType && isa<mlir_ts::TupleType>(objectType.getStorageType()));
                };
                if (toObject && compileOptions.memoryModel == MemoryModelOwn && unionType.getTypes().size() > 1
                    && llvm::all_of(unionType.getTypes(), castByMember) && llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                        auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
                        auto tupleType = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
                        return tupleType && llvm::any_of(tupleType.getFields(), [&](auto &field) {
                            return isa<mlir_ts::RefType>(field.type)
                                || (!mth.isAnyFunctionType(field.type) && mth.ownsHeapMemory(location, field.type)); });
                    }))
                {
                    emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to " << to_print(type) << " is not supported";
                    return mlir::failure();
                }

                mlir::Type unionBaseType;
                if (llvm::all_of(unionType.getTypes(), castByMember)
                    && unionType.getTypes().size() > 1 && mth.isUnionTypeNeedsTag(location, unionType, unionBaseType)
                    && !MLIRTypeHelper::isFirstFieldDiscriminatedUnion(unionType))
                {
                    auto members = unionType.getTypes();
                    // the union's own tag, as the box of it had (which nothing gave back: 48 bytes a cast, rc and own)
                    auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), value);
                    // (a tuple of elements only: a shape lacking a field stays the compile error mapTupleToFields gives)
                    auto targetTuple = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(type));
                    if (targetTuple && llvm::any_of(targetTuple.getFields(), [](auto &field) { return !!field.id; }))
                    {
                        targetTuple = mlir_ts::TupleType();
                    }
                    // A member that lacks elements of the target (`<[number, string, string]>x` of `[number, string] |
                    // [number, string, string]`, holding the first) is made the target with each element it lacks filled
                    // (USER RULING 2026-11-27): "" for a string - null without strict null checks -, 0 for a number, false
                    // for a boolean, undefined where the type admits it (elementFillValue; TypeScript reads undefined).
                    // An element whose type has nothing to fill it with (an object literal's, or a class's, an interface's
                    // or an array's under strict null checks) makes the cast a compile error. (Its cast failed with
                    // nothing said, "failed statement"; then it threw at run time.)
                    if (targetTuple)
                    {
                        for (auto member : members)
                        {
                            auto memberTuple = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(member));
                            if (!memberTuple)
                            {
                                continue;
                            }

                            for (auto [elementIndex, field] : enumerate(targetTuple.getFields()))
                            {
                                if (elementIndex < memberTuple.size() || hasElementFill(field.type))
                                {
                                    continue;
                                }

                                auto diag = emitError(location) << TSLANG_CODE(20376) << "can't cast '" << to_print(member) << "' to '" << to_print(type)
                                                                << "': it has no element " << elementIndex << " of '"
                                                                << to_print(field.type) << "', and nothing fills it";
                                if (compileOptions.strictNullChecks
                                    && isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType>(field.type))
                                {
                                    diag << " under strict null checks (it would be null)";
                                }

                                return mlir::failure();
                            }
                        }
                    }

                    std::function<ValueOrLogicalResult(size_t)> castOf = [&](size_t index) -> ValueOrLogicalResult {
                        auto asMember = [&]() -> ValueOrLogicalResult {
                            auto memberValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, members[index], value);
                            auto memberTuple = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(members[index]));
                            auto shorter = targetTuple && memberTuple && memberTuple.size() < targetTuple.size();
                            fillAbsentTupleElements = shorter;
                            castingUnionMember = targetTuple && memberTuple;
                            auto result = cast(location, type, memberValue, genContext);
                            fillAbsentTupleElements = false;
                            castingUnionMember = false;
                            return result;
                        };

                        if (index + 1 == members.size())
                        {
                            return asMember();
                        }

                        auto holds = builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag,
                                                                            mlir::TypeAttr::get(members[index]));
                        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{type}, holds, true);

                        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                        auto thenValue = asMember();
                        EXIT_IF_FAILED_OR_NO_VALUE(thenValue)
                        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});

                        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                        auto elseValue = castOf(index + 1);
                        EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
                        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

                        builder.setInsertionPointAfter(ifOp);
                        return V(ifOp.getResults().front());
                    };

                    return castOf(0);
                }

                // info, we add "_" extra as scanner append "_" in front of "__";
                auto funcName = ".cast";

                // we need to remove current implementation as we have different implementation per union type
                removeGenericFunctionMap(funcName);
                
                // TODO: must be improved
                stringstream ss;

                auto isNullDest = isa<mlir_ts::NullType>(type);

                StringMap<boolean> typeOfs;
                SmallVector<mlir::Type> classInstances;
                SmallVector<mlir::Type> tupleTypes;
                auto hasUnsupportedType = false;
                auto toBooleanDest = isa<mlir_ts::BooleanType>(type) || isa<mlir_ts::TypePredicateType>(type);
                ss << S("function __cast<T, U>(t: T) : U {\n");
                for (auto subType : normalizedUnion.getTypes())
                {
                /*
                        if (typeof a == 'number') return a; \
                        if (typeof a == 'string') return a; \
                        if (typeof a == 'i32') return a; \
                        if (typeof a == 'class') if (a instanceof U) return a; \
                        return null; \"
                */

                    // true is nullable, false is not
                    mlir::TypeSwitch<mlir::Type>(subType)
                        .Case<mlir_ts::BooleanType>([&](auto _) { typeOfs["boolean"] = false; })
                        .Case<mlir_ts::TypePredicateType>([&](auto _) { typeOfs["boolean"] = false; })
                        .Case<mlir_ts::NumberType>([&](auto _) { typeOfs["number"] = false; })
                        .Case<mlir_ts::StringType>([&](auto _) { typeOfs["string"] = true; })
                        .Case<mlir_ts::CharType>([&](auto _) { typeOfs["char"] = false; })
                        .Case<mlir::IntegerType>([&](auto intType_) {
                            if (intType_.isSignless()) typeOfs["i" + std::to_string(intType_.getWidth())] = false; else
                            if (intType_.isSigned()) typeOfs["s" + std::to_string(intType_.getWidth())] = false; else
                            if (intType_.isUnsigned()) typeOfs["u" + std::to_string(intType_.getWidth())] = false; })
                        .Case<mlir::FloatType>([&](auto floatType_) { typeOfs["f" + std::to_string(floatType_.getWidth())] = false; })
                        .Case<mlir::IndexType>([&](auto _) { typeOfs["index"] = false; })
                        .Case<mlir_ts::BigIntType>([&](auto _) { typeOfs["bigint"] = false; })
                        .Case<mlir_ts::SymbolType>([&](auto _) { typeOfs["symbol"] = false; })
                        .Case<mlir_ts::FunctionType>([&](auto _) { typeOfs["function"] = true; })
                        .Case<mlir_ts::BoundFunctionType>([&](auto _) { typeOfs["function"] = true; })
                        .Case<mlir_ts::HybridFunctionType>([&](auto _) { typeOfs["function"] = true; })
                        .Case<mlir_ts::ExtensionFunctionType>([&](auto _) { typeOfs["function"] = true; })
                        .Case<mlir_ts::ConstructFunctionType>([&](auto _) { typeOfs["function"] = true; })
                        .Case<mlir_ts::ClassType>([&](auto classType_) {
                            typeOfs["class"] = true;
                            classInstances.push_back(classType_);
                        })
                        .Case<mlir_ts::InterfaceType>([&](auto _) { typeOfs["interface"] = true; })
                        .Case<mlir_ts::ArrayType>([&](auto _) { typeOfs["array"] = true; })
                        .Case<mlir_ts::ConstArrayType>([&](auto _) { typeOfs["array"] = true; })
                        .Case<mlir_ts::OpaqueType>([&](auto _) { typeOfs["object"] = true; })
                        .Case<mlir_ts::ObjectType>([&](auto _) { typeOfs["object"] = true; })
                        .Case<mlir_ts::NullType>([&](auto _) { typeOfs["null"] = true; })
                        .Case<mlir_ts::UndefinedType>([&](auto _) { typeOfs["undefined"] = false; })
                        .Case<mlir_ts::TupleType, mlir_ts::ConstTupleType>([&](auto tupleType_) {
                            // an object shape (`number | { x: number }`): its box says "tuple"; tested for truth it
                            // is true. The empty one a `never` field is (`string | []`, the `value` of `{ value:
                            // string } | { value?: never }`) is no value at all: cast to the other members, it is not
                            // there. Any other shape cast to a type it is not stays an error.
                            auto isEmptyShape = mlir::cast<mlir_ts::TupleType>(mth.removeConstType(tupleType_)).size() == 0;
                            if (toBooleanDest || (isEmptyShape && !mth.canCastFromTo(location, tupleType_, type)))
                                typeOfs["tuple"] = false;
                            else
                                hasUnsupportedType = true;
                        })
                        .Default([&](auto type) {
                            LLVM_DEBUG(llvm::dbgs() << "\n\t TypeOf NOT IMPLEMENTED for Type: " << type << "\n";);
                            hasUnsupportedType = true;
                        });
                }

                // a union of primitives and object shapes (`number | { a: number }`, the element of `[3, { a: 4 }]`): no
                // `typeof` tells the shapes, but the tag does - each member is tested for and cast as it is
                // ...and, under -mm=own, a union each of whose members is one of the target union's, or a number it holds
                // as `number` (`string | s32` to `string | number`, an element of `[i, "y" + i]` given to a `(string |
                // number)[]`): the call of `__cast` hands back what it is given, a borrow of it, which own refused to
                // store ("a value that borrows an element cannot be stored"); cast in place, a string read out of the
                // union is copied where it is kept, as any string read is
                // (...or a wider number of its own: `string | s32` to `string | s64`, the element of `["c", 0]` read
                // out of `[["a", 301349860000], ["c", 0]]`, an array of `(string | s32)[] | (string | s64)[]`)
                auto targetUnion = dyn_cast<mlir_ts::UnionType>(type);
                auto numberWidensInto = [](mlir::Type member, mlir::Type targetMember) {
                    if (isa<mlir_ts::NumberType>(targetMember))
                    {
                        return isa<mlir::IntegerType, mlir::FloatType, mlir_ts::NumberType>(member);
                    }

                    auto memberInt = dyn_cast<mlir::IntegerType>(member);
                    if (auto targetInt = dyn_cast<mlir::IntegerType>(targetMember))
                    {
                        return memberInt && memberInt.getSignedness() == targetInt.getSignedness() &&
                               memberInt.getWidth() <= targetInt.getWidth();
                    }

                    if (auto targetFloat = dyn_cast<mlir::FloatType>(targetMember))
                    {
                        return (memberInt && memberInt.getWidth() < targetFloat.getWidth()) ||
                               (isa<mlir::FloatType>(member) &&
                                mlir::cast<mlir::FloatType>(member).getWidth() <= targetFloat.getWidth());
                    }

                    return false;
                };
                auto widensIntoTarget = compileOptions.memoryModel == MemoryModelOwn && targetUnion &&
                    llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(member))
                        {
                            member = literalType.getElementType();
                        }

                        return llvm::any_of(targetUnion.getTypes(), [&](mlir::Type targetMember) {
                            return targetMember == member || numberWidensInto(member, targetMember);
                        });
                    });
                // ...and a union of object types asserted to be another (`l[0] as Shape`, l of two literals, #1597)
                auto assertedObjects = valueIsAsserted && targetUnion && llvm::all_of(unionType.getTypes(), [](mlir::Type member) {
                    return isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType>(member);
                });
                // ...and several object types, one of which the target union has with other fields (`R<number, never>` given
                // where `R<number, string>` is expected, #1755): `typeof` says "object" of each
                auto otherObjects = targetUnion && llvm::count_if(unionType.getTypes(), [](mlir::Type member) {
                                                       return isa<mlir_ts::ObjectType>(member); }) > 1
                    && llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                           return isa<mlir_ts::ObjectType>(member) && !llvm::is_contained(targetUnion.getTypes(), member);
                       });
                // ...and object types asserted to be a dictionary (`o[k] as Record<string, string>`, #2271): each made one by its
                // own fields. The function made below took the object for the dictionary
                auto objectsAsDictionary = llvm::any_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::ObjectType>)
                    && dictionaryClassInfoOf(type, genContext);
                if ((hasUnsupportedType || widensIntoTarget || assertedObjects || otherObjects || objectsAsDictionary)
                    // (one class beside the shapes, `D | { k: "a" }` given as `D | A | B`, is what is none of them)
                    && isUnionToldApartByTag(location, unionType, hasUnsupportedType))
                {
                    return mlirGenOfUnionMember(location, type, value, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                        // `{ ok: false, error: never }` is of no object: its branch is never taken
                        auto objectType = dyn_cast<mlir_ts::ObjectType>(memberValue.getType());
                        auto tupleType = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
                        if (tupleType && llvm::any_of(tupleType.getFields(), [](auto &field) { return isa<mlir_ts::NeverType>(field.type); }))
                        {
                            return V(builder.create<mlir_ts::DefaultOp>(location, type));
                        }

                        return cast(location, type, memberValue, genContext);
                    }, genContext);
                }

                if (hasUnsupportedType)
                {
                    // e.g. a tuple/object-literal-shaped member of the union - see the
                    // "must be improved"/"can't handle types such as 2 tuples in union"
                    // TODO on castFromUnion's declaration; typeof-based dispatch can't
                    // distinguish these today, that's a separate, larger redesign.
                    emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to " << to_print(type) << " is not supported";
                    return mlir::failure();
                }

                auto toBoolean = isa<mlir_ts::BooleanType>(type) || isa<mlir_ts::TypePredicateType>(type);

                // The tag says "class"; `instanceof` tells the classes apart. A @cpp class's objects
                // are C++ objects with no type information, so `instanceof` refuses them: when the
                // class need not be told - the only class of the union, or tested for truth, as
                // `h && n == 3` with h a `Handle | null` is - `typeof` has already narrowed t enough.
                // Otherwise only the other classes are tested.
                // `v as A | B` of a `v: A | B | string`: some of its members asserted
                auto asUnionType = dyn_cast<mlir_ts::UnionType>(type);
                auto isPartOfUnion = asUnionType && llvm::all_of(asUnionType.getTypes(), [&](mlir::Type member) {
                    return llvm::is_contained(unionType.getTypes(), member) && !isa<mlir_ts::OpaqueType>(member); });
                auto writeClassTests = [&]() {
                    auto hasCppClass = llvm::any_of(classInstances, [&](mlir::Type classType) { return isCppVTableClass(classType); });
                    // (nor is a dictionary told by `instanceof`: the only class of the union, it is the one)
                    auto onlyDictionary = classInstances.size() == 1 && dictionaryClassInfoOf(classInstances.front(), genContext) != nullptr;
                    // (nor a number: `reduce<number>` over a `Json[]`, whose elements may be dictionaries, #2173)
                    if (onlyDictionary && isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType, mlir_ts::BigIntType>(type))
                    {
                        ss << S("throw \"Can't cast from union type\";\n");
                        return;
                    }

                    if (onlyDictionary || (hasCppClass && (toBoolean || classInstances.size() == 1)))
                    {
                        ss << S("return t;\n");
                        return;
                    }

                    ss << S("{ \n");

                    for (auto [index, classType] : enumerate(classInstances))
                    {
                        if (isCppVTableClass(classType))
                        {
                            continue;
                        }

                        // (a class that can't be made the target is none: thrown below, #2394)
                        // (nor one the smaller union asserted has not: `v as A | number` of an `A | B | number`)
                        if ((isa<mlir_ts::ClassType>(type) || isPartOfUnion) && classType != type
                            && !(isPartOfUnion && llvm::is_contained(mlir::cast<mlir_ts::UnionType>(type).getTypes(), classType))
                            && !castCompiles(location, classType, type, genContext))
                        {
                            continue;
                        }

                        ss << S("if (t instanceof TYPE_INST_ALIAS");
                        ss << index;
                        ss << S(") return t;\n");
                    }

                    ss << S(" }\n");
                };

                // A union whose actual type has no null member but whose members all hold null in
                // their own pointer (`A | B | null`) is null when that pointer is null, whatever its
                // tag: asked first, so that no member's test - `instanceof` reads the vtable - meets a
                // null instance. A tag of its own for null is then never the one that tells.
                mlir::Type actualType;
                auto actualUnionType = mth.isUnionTypeNeedsTag(location, unionType, actualType)
                    ? dyn_cast<mlir_ts::UnionType>(actualType) : mlir_ts::UnionType();
                if (actualUnionType && mth.isNullAbsorbingUnion(actualUnionType))
                {
                    typeOfs.erase("null");

                    // false tested for truth, the text "null" as text (`String(null)`), null where the
                    // target takes null, and otherwise no value at all - as the end of this function
                    auto targetTakesNull = isa<mlir_ts::NullType>(type)
                        || (isa<mlir_ts::UnionType>(type)
                            && llvm::any_of(mlir::cast<mlir_ts::UnionType>(type).getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); }))
                        || (!compileOptions.strictNullChecks && MLIRTypeHelper::isNullAbsorbingType(type));
                    ss << S("if (t === null) ")
                       << (toBoolean ? S("return false;")
                           : isa<mlir_ts::StringType>(type) ? S("return \"null\";")
                           : targetTakesNull ? S("return null;")
                           : S("throw \"Can't cast from union type\";"))
                       << S("\n");
                }

                if (isNullDest)
                {
                    // to null
                    auto next = false;
                    for (auto& pair : typeOfs)
                    {
                        auto isNullable = pair.getValue();
                        if (next) ss << S(" else ");

                        ss << S("if (typeof t == '");
                        ss << stows(pair.getKey().str());
                        ss << S("') ");
                        if (pair.getKey() == "class")
                        {
                            writeClassTests();
                        }
                        else
                        {
                            if (isNullable)
                                ss << S("return t;\n");
                            else
                                ss << S("return -1;\n");
                        }

                        next = true;
                    }                   
                }
                else
                {
                    // Tested for truth, a null or undefined member is false, as for an `any`
                    // (castFromAny). `return t` there cast null to boolean - "can't cast from 'null'
                    // to 'boolean'" - so a union of null and two or more other types, which is what
                    // `enabled && handle` makes of a boolean and a `Handle | null`, could not be
                    // tested in an `if` at all.

                    // A member of the union asserted (`v as T[]` of a `number | T[] | { a: number }`): what is of another kind is
                    // not it. `return t` of an object or a class there did not compile (#2431), and that of an array as a
                    // function, or as an object, gave the one's pointer as the other
                    auto isMember = llvm::is_contained(unionType.getTypes(), type)
                        && llvm::none_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::OpaqueType>);
                    auto isOfAnotherKind = [&](StringRef kind) {
                        if (isPartOfUnion && llvm::is_contained({"string", "number", "boolean", "bigint", "symbol", "array", "function", "class"}, kind))
                        {
                            TypeOfOpHelper toh(builder);
                            return llvm::none_of(asUnionType.getTypes(), [&](mlir::Type member) { return toh.typeOfAsString(member) == kind; });
                        }

                        if (!isMember || kind == "null" || kind == "undefined")
                        {
                            return false;
                        }

                        if (isa<mlir_ts::ArrayType>(type))
                        {
                            return kind != "array";
                        }

                        if (mth.isAnyFunctionType(type))
                        {
                            return kind != "function";
                        }

                        if (isa<mlir_ts::ObjectType>(type))
                        {
                            return kind == "array" || kind == "function";
                        }

                        if ((kind == "array" || kind == "object")
                            && isa<mlir_ts::NumberType, mlir_ts::BigIntType, mlir_ts::SymbolType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type))
                        {
                            return true;
                        }

                        // (as text, where nothing is asserted, a function stays an error)
                        return kind == "function" && memberIsAsserted
                            && isa<mlir_ts::StringType, mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(type);
                    };

                    // default
                    auto next = false;
                    for (auto& pair : typeOfs)
                    {
                        if (next) ss << S(" else ");

                        ss << S("if (typeof t == '");
                        ss << stows(pair.getKey().str());
                        ss << S("') ");
                        if (toBoolean && (pair.getKey() == "null" || pair.getKey() == "undefined"))
                        {
                            ss << S("return false;\n");
                        }
                        else if (isOfAnotherKind(pair.getKey()))
                        {
                            ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else if (pair.getKey() == "tuple")
                        {
                            if (toBoolean)
                                ss << S("return true;\n");
                            else
                                ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else if (pair.getKey() == "class")
                        {
                            writeClassTests();
                        }
                        else if (pair.getKey() == "null" && compileOptions.strictNullChecks
                                 && !isa<mlir_ts::StringType, mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::NullType>(type)
                                 && !(isa<mlir_ts::UnionType>(type)
                                      && llvm::any_of(mlir::cast<mlir_ts::UnionType>(type).getTypes(),
                                                      [](mlir::Type member) { return isa<mlir_ts::NullType>(member); })))
                        {
                            // `<number>x` of an `x: number | null` (TypeScript's assertion): its number, and a null there is
                            // no number - `return t` was the compile error "can't cast from 'null' to 'number'" (#1890: the
                            // library's reduce over a `(number | null)[]` with a `number` accumulator)
                            ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else if (isa<mlir_ts::ClassType>(type) && llvm::is_contained(unionType.getTypes(), type)
                                 && pair.getKey() != "null" && pair.getKey() != "undefined" && pair.getKey() != "object"
                                 && pair.getKey() != "interface")
                        {
                            // `<A>v` of a `v: string | A`: a string, or an array, is no A - "invalid cast from string to A"
                            // (#2118: a dictionary among other members, for JSON.stringify)
                            ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type) && pair.getKey() != "array"
                                 && pair.getKey() != "null" && pair.getKey() != "undefined" && pair.getKey() != "object")
                        {
                            // a primitive is no array: the element of `["a", [1, 2]]`, a `(string | number[])[]`,
                            // spread into `(name: string, values: number[])` is cast to number[] holding the array
                            // (`return t` there was the compile error "cast from 'string' to array type")
                            ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else if (isa<mlir_ts::ObjectType>(type) &&
                                 (pair.getKey() == "number" || pair.getKey() == "string" || pair.getKey() == "boolean" ||
                                  pair.getKey() == "bigint" || pair.getKey() == "symbol"))
                        {
                            // ...nor an object of a type literal: `v as { d: string }` of a `number | { d: string }`
                            // cast the number's bits to an object (-mm=own: "returns a borrow of its argument on some
                            // paths and another value on others", 20780, #2075)
                            ss << S("throw \"Can't cast from union type\";\n");
                        }
                        else
                        {
                            ss << S("return t;\n");
                        }

                        next = true;
                    }
                }

                ss << "\nthrow \"Can't cast from union type\";\n";                    
                ss << S("}\n");

                auto src = ss.str();

                // kept until the call below has instantiated the function - see castPrimitiveTypeFromAny
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;

                if (mlir::failed(parsePartialStatements(src)))
                {
                    assert(false);
                    return mlir::failure();
                }

                auto funcResult = resolveIdentifier(location, funcName, genContext);

                assert(funcResult);

                GenContext funcCallGenContext(genContext);
                funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", value.getType());
                funcCallGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_U", type);

                for (auto [index, instanceOfType] : enumerate(classInstances))
                {
                    funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_INST_ALIAS" + std::to_string(index), instanceOfType);
                }

                for (auto [index, tupleType] : enumerate(tupleTypes))
                {
                    funcCallGenContext.typeAliasMap.insert_or_assign("TYPE_TUPLE_ALIAS" + std::to_string(index), tupleType);
                }

                SmallVector<mlir::Value, 4> operands;
                operands.push_back(value);

                NodeFactory nf(NodeFactoryFlags::None);
                return mlirGenCallExpression(
                    location, 
                    funcResult, 
                    { 
                        nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()), 
                        nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_U")).as<Node>()) 
                    }, 
                    operands,
                    funcCallGenContext);
            }

            // a union whose members merge into one type (shapes with the same fields): no member to test for
            emitError(location) << TSLANG_CODE(20375) << "Cast from " << to_print(value.getType()) << " to " << to_print(type) << " is not supported";
        }

        return mlir::failure();
    }

    // A union of a class and null needs no tag: it is the object's pointer, null when the union
    // holds null. A plain cast to string read that pointer as the text - the object's bytes, or a
    // crash for null - so test it first, as `??` does, and give the object its toString. (A null
    // `string` stays null when converted; it reads as "null" where it is printed or concatenated,
    // see nullStringAsText in LowerToLLVM.)
    ValueOrLogicalResult MLIRGenImpl::castNullableToString(mlir::Location location, mlir::Type type, mlir::Value value, mlir::Type baseType, const GenContext &genContext)
    {
        return nullableToString(location, value, baseType, [&](mlir::Value present) { return cast(location, type, present, genContext); },
                                genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::nullableToString(mlir::Location location, mlir::Value value, mlir::Type baseType,
                                                       llvm::function_ref<ValueOrLogicalResult(mlir::Value)> textOf,
                                                       const GenContext &genContext)
    {
        mlir::Type type = getStringType();
        // an interface that may be null: its own text tells a null one (castInterfaceToString)
        if (isa<mlir_ts::InterfaceType>(baseType))
        {
            return textOf(V(builder.create<mlir_ts::CastOp>(location, baseType, value)));
        }

        // a class is compared as its pointer; a @value type's union as itself, whose null is a pointer
        // in it (the lowering's valueNullCompare)
        mlir::Value compared = value;
        if (!isa<mlir_ts::ValueType>(baseType))
        {
            CAST_A(opaqueValue, location, getOpaqueType(), value, genContext);
            compared = opaqueValue;
        }

        auto nullVal = builder.create<mlir_ts::NullOp>(location, getNullType());
        auto isNull = builder.create<mlir_ts::LogicalBinaryOp>(
            location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), compared,
            nullVal);

        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{type}, isNull, true);

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        auto nullText = builder.create<mlir_ts::ConstantOp>(location, type, builder.getStringAttr(NULL_NAME));
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{nullText});

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        // the union as its base type, now known not to be null: the same pointer, or the same value
        auto baseValue = V(builder.create<mlir_ts::CastOp>(location, baseType, value));
        auto text = textOf(baseValue);
        EXIT_IF_FAILED_OR_NO_VALUE(text)
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(text)});

        builder.setInsertionPointAfter(ifOp);

        return V(ifOp.getResults().front());
    }

    // An interface with an index signature (`[key: string]: T`) is read and written through methods an object
    // literal does not have: given one, the cast failed with nothing said ("failed statement").
    mlir::LogicalResult MLIRGenImpl::checkObjectForIndexSignature(mlir::Location location, InterfaceInfo::TypePtr interfaceInfo)
    {
        if (!interfaceInfo)
        {
            return mlir::success();
        }

        std::function<bool(InterfaceInfo::TypePtr)> hasIndex = [&](InterfaceInfo::TypePtr info) {
            return !info->indexes.empty()
                || llvm::any_of(info->extends, [&](auto &extended) { return extended.second && hasIndex(extended.second); });
        };

        if (hasIndex(interfaceInfo))
        {
            emitError(location) << TSLANG_CODE(20377) << "an object can't be given as interface '" << interfaceInfo->fullName
                                << "' yet: it has an index signature ([key: K]: T). Use a Map, or an interface "
                                << "of named members";
            return mlir::failure();
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::castTupleToInterface(mlir::Location location, mlir::Value in, mlir::Type tupleTypeIn,
                                     mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {

        auto tupleType = mth.convertConstTupleTypeToTupleType(tupleTypeIn);
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        if (!interfaceInfo)
        {
            // an instance of a generic interface not made where the cast is (a generic arrow's `W<p>` return
            // type, instantiated as the arrow is given a type): it was read through a null pointer
            emitError(location) << TSLANG_CODE(20378) << "can't find interface '" << interfaceType.getName().getValue() << "'";
            return mlir::failure();
        }

        if (mlir::failed(checkObjectForIndexSignature(location, interfaceInfo)))
        {
            return mlir::failure();
        }

        auto inEffective = in;

        auto srcTuple = mlir::cast<mlir_ts::TupleType>(tupleType);
        if (mlir::failed(mth.canCastTupleToInterface(location, srcTuple, interfaceInfo, true)))
        {
            SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::failed(getInterfaceCloneFields(srcTuple.getFields(), interfaceInfo, builder.getContext(), fields,
                    [&](mlir::Type src, mlir::Type dest) {
                        return mth.TestFunctionTypesMatchWithObjectMethods(location, src, dest).result == MatchResultType::Match
                            || mth.isResultWideningFieldFunction(location, src, dest);
                    })))
            {
                return mlir::failure();
            }

            auto newInterfaceTupleType = getTupleType(fields);
            CAST(inEffective, location, newInterfaceTupleType, inEffective, genContext);
            tupleType = newInterfaceTupleType;

            emitWarning(location) << TSLANG_CODE(20379) << "" << "Cloned object is used. Ensure all types are matching to interface: " << interfaceInfo->fullName;
        }

        // a field the interface does not name is as a variable's would be, a number for `y: 2`: the object may be seen as an
        // interface that does (`v as Q`, `"y" in v`), which read the s32 as a number (#2927)
        {
            SmallVector<mlir_ts::FieldInfo> fields(mlir::cast<mlir_ts::TupleType>(tupleType).getFields());
            auto widened = false;
            for (auto &field : fields)
            {
                // (what the field of a literal holds as well, which is nobody else's yet: `list: [5]`, a number[])
                auto wideType = isa<mlir_ts::ConstTupleType>(inEffective.getType()) ? integersAsNumbers(field.type)
                              : field.type == builder.getIntegerType(32, true)      ? mlir::Type(getNumberType())
                                                                                    : field.type;
                if (field.id && wideType != field.type && !mth.getFieldTypeByFieldName(interfaceType, field.id))
                {
                    field.type = wideType;
                    widened = true;
                }
            }

            if (widened)
            {
                tupleType = getTupleType(fields);
                CAST(inEffective, location, tupleType, inEffective, genContext);
            }
        }

        // the arrays of a literal that stayed a constant are its constant data: the object's are arrays of its own, as a tuple's are
        // (copyArraysOfConstTuple). `const c: Ctx = { log: [] }; c.log.push("a")` grew the constant (#2293)
        if (isa<mlir_ts::ConstTupleType>(inEffective.getType()) && MLIRTypeHelper::constTupleHoldsArray(inEffective.getType()))
        {
            CAST(inEffective, location, tupleType, inEffective, genContext);
        }

        // TODO: finish it, what to finish it? maybe optimization not to create extra object?
        // convert Tuple to Object
        auto objType = mlir_ts::ObjectType::get(tupleType);
        auto valueAddr = builder.create<mlir_ts::NewOp>(location, mlir_ts::ValueRefType::get(tupleType), builder.getBoolAttr(false));

        // this block releases what its fields hold when it dies, so it has to take a reference
        // to each of them first - the same debt an array literal's data block carries (§9.21),
        // and inert until an interface became an owner (§9.31), which is why it went unnoticed
        // (not under -mm=own in a global's initializer: the block takes them over, ownGlobalBoxTakesFields)
        if (!ownGlobalBoxTakesFields())
        {
            mlirGenRetainCaptured(location, mlir::ValueRange{inEffective});
        }

        builder.create<mlir_ts::StoreOp>(location, inEffective, valueAddr);
        auto inCasted = builder.create<mlir_ts::CastOp>(location, objType, valueAddr);

        return castObjectToInterface(location, inCasted, objType, interfaceInfo, genContext, /*freshBlock=*/true);
    }

    ValueOrLogicalResult MLIRGenImpl::castObjectToInterface(mlir::Location location, mlir::Value in, mlir_ts::ObjectType objType,
                                    mlir_ts::InterfaceType interfaceType, const GenContext &genContext)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        return castObjectToInterface(location, in, objType, interfaceInfo, genContext);
    }

    // whether the field that holds what an object's functions captured is at another place in a clone of the object, whose fields
    // before it have other types (`k: 1`, 4 bytes, as a number's 8)
    static bool capturedFieldMoves(mlir::ArrayRef<mlir_ts::FieldInfo> fields, mlir::ArrayRef<mlir_ts::FieldInfo> cloneFields,
                                   uint64_t pointerSize)
    {
        // the bytes a field takes, each at a multiple of them; 0 where it is not known here
        auto sizeOf = [](mlir::Type type) -> uint64_t {
            if (isa<mlir_ts::NumberType>(type))
            {
                return 8;
            }

            if (isa<mlir_ts::BooleanType>(type))
            {
                return 1;
            }

            return isa<mlir::IntegerType, mlir::FloatType>(type) ? llvm::divideCeil(type.getIntOrFloatBitWidth(), 8) : 0;
        };
        auto holdsCaptured = [](const mlir_ts::FieldInfo &field) {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            return name && name.getValue().starts_with(CAPTURED_NAME);
        };
        auto hasCaptured = llvm::any_of(fields, holdsCaptured);
        uint64_t place = 0, clonePlace = 0;
        for (auto [index, field] : llvm::enumerate(fields))
        {
            auto isCaptured = holdsCaptured(field);
            if (index >= cloneFields.size() || cloneFields[index].id != field.id)
            {
                return hasCaptured;
            }

            auto cloneType = cloneFields[index].type;
            auto bothPointers = isa<mlir_ts::FunctionType>(field.type) && isa<mlir_ts::FunctionType>(cloneType);
            auto size = bothPointers || isCaptured ? pointerSize : sizeOf(field.type);
            auto cloneSize = bothPointers || isCaptured ? pointerSize : sizeOf(cloneType);
            if (size && cloneSize)
            {
                place = llvm::alignTo(place, size);
                clonePlace = llvm::alignTo(clonePlace, cloneSize);
            }
            // (of a size not known here: what comes after it is at one place only where it is itself, and it is of one type)
            else if (field.type != cloneType || llvm::alignTo(place, pointerSize) != llvm::alignTo(clonePlace, pointerSize))
            {
                return hasCaptured;
            }
            else
            {
                place = clonePlace = 0;
            }

            if (isCaptured)
            {
                return place != clonePlace;
            }

            if (size && cloneSize)
            {
                place += size;
                clonePlace += cloneSize;
            }
        }

        return false;
    }

    ValueOrLogicalResult MLIRGenImpl::castObjectToInterface(mlir::Location location, mlir::Value in, mlir_ts::ObjectType objType,
                                    InterfaceInfo::TypePtr interfaceInfo, const GenContext &genContext,
                                    bool freshBlock)
    {
        if (mlir::failed(checkObjectForIndexSignature(location, interfaceInfo)))
        {
            return mlir::failure();
        }

        auto inEffective = in;
        auto effectiveObjType = objType;
        // same field-type-coercion fallback as castTupleToInterface (e.g. a literal
        // integer field inferred as si32 vs an interface declaring `number`): an
        // object literal with methods is boxed as ObjectType before ever reaching
        // castTupleToInterface (see docs/object-literal-boxing-design.md), so that
        // cast's clone-and-coerce step must be duplicated here rather than relying
        // on falling through to it.
        if (auto storageTuple = dyn_cast<mlir_ts::TupleType>(objType.getStorageType()))
        {
            if (mlir::failed(mth.canCastTupleToInterface(location, storageTuple, interfaceInfo, true)))
            {
                SmallVector<mlir_ts::FieldInfo> fields;
                if (mlir::failed(getInterfaceCloneFields(storageTuple.getFields(), interfaceInfo, builder.getContext(), fields,
                    [&](mlir::Type src, mlir::Type dest) {
                        return mth.TestFunctionTypesMatchWithObjectMethods(location, src, dest).result == MatchResultType::Match
                            || mth.isResultWideningFieldFunction(location, src, dest);
                    })))
                {
                    return mlir::failure();
                }

                // An object literal's members take this very block for `this`, laid out as it is: given the
                // clone through the interface, a member writing a field the clone widened (`count: 0`, an
                // s32, for `count: number`) writes it as the narrow type into the wider slot, and the
                // interface reads garbage. Such an object cannot be cast; its field has to be the
                // interface's type. One whose members never name that field through `this` can. An object
                // made in another module has no record here: any method of it may.
                auto isMethod = [](mlir::Type type) {
                    return isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type);
                };
                auto thisFields = objectLiteralThisFields.find(storageTuple);
                auto recorded = thisFields != objectLiteralThisFields.end();
                auto namedThroughThis = [&](mlir::Attribute id) {
                    auto name = dyn_cast<mlir::StringAttr>(id);
                    return !recorded || !name || thisFields->second.contains(name.getValue()) || thisFields->second.contains("");
                };
                // (a field the interface does not name is a number in the copy, as in castTupleToInterface: it may be seen as another)
                if (llvm::none_of(storageTuple.getFields(), [&](auto &field) { return isMethod(field.type); }))
                {
                    for (auto &field : fields)
                    {
                        if (field.id && field.type == builder.getIntegerType(32, true)
                            && !mth.getFieldTypeByFieldName(interfaceInfo->interfaceType, field.id))
                        {
                            field.type = getNumberType();
                        }
                    }
                }

                // (what a member captured is read through its `this` as well, from where the object as it is has it)
                auto capturesMove = capturedFieldMoves(storageTuple.getFields(), fields, compileOptions.sizeBits() / 8);
                if (recorded || llvm::any_of(storageTuple.getFields(), [&](auto &field) { return isMethod(field.type); }))
                {
                    for (auto &field : storageTuple.getFields())
                    {
                        auto found = llvm::find_if(fields, [&](auto &cloneField) { return cloneField.id == field.id; });
                        if (found == fields.end() || found->type == field.type || isMethod(field.type) ||
                            (!capturesMove && !namedThroughThis(field.id)))
                        {
                            continue;
                        }

                        auto diag = emitError(location) << TSLANG_CODE(20380) << "field '";
                        if (auto name = dyn_cast<mlir::StringAttr>(field.id))
                        {
                            diag << name.getValue();
                        }
                        else
                        {
                            diag << field.id;
                        }

                        diag << "' of the object is '" << to_print(field.type)
                                            << "' but interface '" << interfaceInfo->fullName << "' declares '"
                                            << to_print(found->type)
                                            << "': the object's methods would not see the converted field. Give the field "
                                               "the interface's type (for a number, a literal such as `0.0`, or `<number>0`)";
                        return mlir::failure();
                    }
                }

                auto newInterfaceTupleType = getTupleType(fields);

                CAST_A(unboxed, location, newInterfaceTupleType, in, genContext);

                auto valueAddr = builder.create<mlir_ts::NewOp>(location, mlir_ts::ValueRefType::get(newInterfaceTupleType), builder.getBoolAttr(false));

                // as in castTupleToInterface: the clone's block owns what it holds
                mlirGenRetainCaptured(location, mlir::ValueRange{unboxed});

                builder.create<mlir_ts::StoreOp>(location, unboxed, valueAddr);
                effectiveObjType = mlir_ts::ObjectType::get(newInterfaceTupleType);
                inEffective = builder.create<mlir_ts::CastOp>(location, effectiveObjType, valueAddr);
                freshBlock = true;

                emitWarning(location) << TSLANG_CODE(20379) << "" << "Cloned object is used. Ensure all types are matching to interface: " << interfaceInfo->fullName;
            }
        }

        auto result = mlirGenCreateInterfaceVTableForObject(location, inEffective, effectiveObjType, interfaceInfo, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto createdInterfaceVTableForObject = V(result);

        LLVM_DEBUG(llvm::dbgs() << "\n!!"
                                << "@ created interface:" << createdInterfaceVTableForObject << "\n";);

        mlir::Value interfaceValue = builder.create<mlir_ts::NewInterfaceOp>(location,
            mlir::TypeRange{interfaceInfo->interfaceType}, inEffective, createdInterfaceVTableForObject);

        // An interface made from an object is a reference of its own, and on the paths that
        // reach here the object is very often a block allocated a few lines above for exactly
        // this cast - so nothing else holds it, and nothing else will give it back.
        //
        // Handing the result a reference is what lets every receiver treat it uniformly: a
        // local consumes it (§9.25), a return forwards it, and one that goes to an argument and
        // is then dropped - `trace({ start: pos, dir: rd }, scene)`, which is what this cast is
        // mostly used for - is released at the end of the block that made it (§9.30). Without
        // the +1 that last shape has no owner at all and neither retains nor releases, which is
        // where the whole of raytrace's remaining leak sat.
        //
        // -mm=own: not when the object is a new block that carries its reference itself (a boxed object literal,
        // mlirGen(ObjectLiteralExpression)): the interface is then a view of it, as one of a class object is, and the
        // object stays its one owner - two owners of one block was "a second reference"
        auto objectCastOp = inEffective.getDefiningOp<mlir_ts::CastOp>();
        auto ownedLiteralBox = objectCastOp && objectCastOp->hasAttr(OWNED_RESULT_ATTR_NAME) &&
                               objectCastOp.getIn().getDefiningOp<mlir_ts::NewOp>();
        // (nor, under -mm=own, for any object of fields: object-literal references, stage 4 - a block whose owner holds
        // it, `const q: Options<number> = held`, as one of a class object is)
        // ...but a block made here for the interface (castTupleToInterface's box of a tuple value, a clone:
        // `freshBlock`) has no owner but the interface: as a view nothing gave it back, and
        // `h2({ v: mv(2), items: [mv(6)] })` or `const y: IY = { .. }` leaked the block and what it held (#1328). Not in a
        // global's initializer: the global holds that block for the program's life (ownGlobalBoxTakesFields)
        auto objectOfFields = isa<mlir_ts::TupleType>(effectiveObjType.getStorageType()) &&
                              !(freshBlock && !ownGlobalBoxTakesFields());
        if (!(compileOptions.memoryModel == MemoryModelOwn && (ownedLiteralBox || objectOfFields)))
        {
            builder.create<mlir_ts::RetainOp>(location, interfaceValue);
            interfaceValue.getDefiningOp()->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        return V(interfaceValue);
    }

    mlir_ts::CreateBoundFunctionOp MLIRGenImpl::createBoundMethodFromExtensionMethod(mlir::Location location, mlir_ts::CreateExtensionFunctionOp createExtentionFunction)
    {
        auto extFuncType = createExtentionFunction.getType();
        auto boundFuncVal = builder.create<mlir_ts::CreateBoundFunctionOp>(
            location, 
            getBoundFunctionType(
                extFuncType.getInputs(), 
                extFuncType.getResults(), 
                extFuncType.isVarArg()), 
            createExtentionFunction.getThisVal(), createExtentionFunction.getFunc());            

        return boundFuncVal;
    }

    std::string MLIRGenImpl::throwTypeErrorSource(StringRef message)
    {
        // (the message may name a type, printed with quotes: `Entry<{"name": string}>`)
        std::string text;
        for (auto character : message)
        {
            text += character == '"' || character == '\\' ? std::string("\\") + character : std::string(1, character);
        }

        // without the default library, a string, as a failed cast from `any` throws
        return getClassInfoByFullName("TypeError") ? "throw new TypeError(\"" + text + "\");"
                                                   : "throw \"TypeError: " + text + "\";";
    }

    // The adapter of a function type F with n parameters, `required` of them not optional:
    //
    //   function __any_call_<n>_<required>[_v]<F, P0, ..., Pn-1>(box: any, args: any[]): any {
    //       if (args.length < required) throw new TypeError(...);
    //       const f = <F>box;
    //       return f(<P0>args[0], ..., (args.length > k ? <Pk>args[k] : undefined));
    //   }
    //
    // instantiated for F and its parameter types: each argument is cast from `any` as any value is (a
    // class checked, a number converted), and the result boxed. One generic per shape; the instance, named
    // by its type arguments, is made once per module as every generic instance is. Not for a generic
    // function, a method (its `this` first), C varargs or -mm=own (user ruling 11-18: no calls of `any`
    // there yet). Whatever fails here leaves the type without an adapter, and a call of it a TypeError:
    // boxing a function must not stop a program that compiled from compiling.
    void MLIRGenImpl::ensureAnyCallAdapter(mlir::Location location, mlir::Type funcType, const GenContext &genContext)
    {
        if (compileOptions.memoryModel == MemoryModelOwn || genContext.allowPartialResolve || mth.isGenericType(funcType))
        {
            return;
        }

        mlir::ArrayRef<mlir::Type> inputs;
        mlir::ArrayRef<mlir::Type> results;
        auto isVarArg = false;
        if (auto functionType = dyn_cast<mlir_ts::FunctionType>(funcType))
        {
            inputs = functionType.getInputs();
            results = functionType.getResults();
            isVarArg = functionType.isVarArg();
            if (functionType.isCVarArg())
            {
                return;
            }
        }
        else if (auto hybridFunctionType = dyn_cast<mlir_ts::HybridFunctionType>(funcType))
        {
            inputs = hybridFunctionType.getInputs();
            results = hybridFunctionType.getResults();
            isVarArg = hybridFunctionType.isVarArg();
            if (hybridFunctionType.isCVarArg())
            {
                return;
            }
        }
        else if (auto boundFunctionType = dyn_cast<mlir_ts::BoundFunctionType>(funcType))
        {
            // a closure (its captures bound) or a method read off its object: called without what is bound
            if (boundFunctionType.getInputs().empty())
            {
                return;
            }

            inputs = boundFunctionType.getInputs().drop_front();
            results = boundFunctionType.getResults();
            isVarArg = boundFunctionType.isVarArg();
        }
        else
        {
            return;
        }

        if (!isa<mlir_ts::BoundFunctionType>(funcType) && !inputs.empty() && mth.isThisParamType(inputs.front()))
        {
            return;
        }

        // a rest parameter takes the arguments from its place on, each cast to its element's type (#2130)
        mlir::Type restElementType;
        if (isVarArg)
        {
            auto restType = inputs.empty() ? mlir_ts::ArrayType() : dyn_cast<mlir_ts::ArrayType>(inputs.back());
            if (!restType || isa<mlir_ts::UnionType>(mth.stripOptionalType(restType.getElementType())))
            {
                return;
            }

            restElementType = restType.getElementType();
        }

        // a value of type any is not cast to a union: a function taking one (`pattern: string | RegExp`) is not called
        // through any (its adapter did not compile, and the module with it)
        if (llvm::any_of(inputs, [&](mlir::Type input) { return isa<mlir_ts::UnionType>(mth.stripOptionalType(input)); }))
        {
            return;
        }

        auto hash = MLIRHelper::hashOfType(funcType);
        if (anyCallAdaptersInProgress.contains(hash))
        {
            return;
        }

        anyCallAdaptersInProgress.insert(hash);
        auto inProgress = llvm::make_scope_exit([&]() { anyCallAdaptersInProgress.erase(hash); });

        auto count = inputs.size();
        size_t required = 0;
        for (auto [index, input] : enumerate(inputs))
        {
            if (!isa<mlir_ts::OptionalType>(input) && !(isVarArg && index + 1 == count))
            {
                required = index + 1;
            }
        }

        auto isVoid = results.empty() || isa<mlir_ts::VoidType>(results.front());
        auto name = "__any_call_" + std::to_string(count) + "_" + std::to_string(required) + (isVarArg ? "_r" : "") + (isVoid ? "_v" : "");

        // nothing said while it is made reaches the program: what fails only leaves the type without one
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &) {});
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        GenContext adapterGenContext(genContext);
        adapterGenContext.postponedMessages = &postponedMessages;

        mlir::OpBuilder::InsertionGuard insertionGuard(builder);

        // a helper is named with a "." (helperSourceName), a name no program can write
        auto funcName = "." + name.substr(2);
        auto funcRef = resolveIdentifier(location, funcName, adapterGenContext);
        if (!funcRef)
        {
            std::string src = "function " + name + "<F";
            for (size_t index = 0; index < count; index++)
            {
                src += ", P" + std::to_string(index);
            }

            src += ">(box: any, args: any[]): any {\n";
            if (required > 0)
            {
                src += "if (args.length < " + std::to_string(required) + ") " +
                       throwTypeErrorSource("the function takes " + std::to_string(required) + " argument(s)") + "\n";
            }

            src += "const f = <F>box;\n";
            std::string call = "f(";
            if (isVarArg)
            {
                auto first = std::to_string(count - 1);
                src += "const r: P" + first + "[] = [];\nfor (let i = " + first + "; i < args.length; i++) r.push(<P" + first + ">args[i]);\n";
            }

            for (size_t index = 0; index < count; index++)
            {
                if (isVarArg && index + 1 == count)
                {
                    call += index ? ", ...r" : "...r";
                    continue;
                }

                auto argument = "<P" + std::to_string(index) + ">args[" + std::to_string(index) + "]";
                call += (index ? ", " : "") +
                        (index < required ? argument
                                          : "(args.length > " + std::to_string(index) + " ? " + argument + " : undefined)");
            }

            call += ")";
            src += isVoid ? call + ";\nreturn undefined;\n}\n" : "return " + call + ";\n}\n";

            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return;
            }

            funcRef = resolveIdentifier(location, funcName, adapterGenContext);
            if (!funcRef)
            {
                return;
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<TypeNode> typeArguments;
        adapterGenContext.typeAliasMap.insert_or_assign(".ANY_CALL_F", funcType);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ANY_CALL_F")).as<Node>()));
        for (auto [index, input] : enumerate(inputs))
        {
            auto alias = ".ANY_CALL_P" + std::to_string(index);
            adapterGenContext.typeAliasMap.insert_or_assign(alias, isVarArg && index + 1 == count ? restElementType : input);
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
        }

        SmallVector<mlir::Value, 4> noOperands;
        MLIRValueGuard<mlir::Type> adapterFunctionGuard(anyCallAdapterFunction);
        anyCallAdapterFunction = funcType;
        auto instance = mlirGenSpecialized(location, funcRef, typeArguments, noOperands, adapterGenContext);
        if (instance.failed_or_no_value())
        {
            return;
        }

        auto symbolRefOp = V(instance).getDefiningOp<mlir_ts::SymbolRefOp>();
        if (!symbolRefOp || !postponedMessages.empty())
        {
            return;
        }

        // nothing calls it by name - the descriptor takes its address in TypeDescriptorOpLowering - so it is
        // public: private, SymbolDCE erased it before then (the JIT's pipeline)
        auto adapterName = symbolRefOp.getIdentifierAttr().getValue();
        if (auto adapterOp = theModule.lookupSymbol(adapterName))
        {
            if (auto adapterFunc = dyn_cast<mlir_ts::FuncOp>(adapterOp); adapterFunc && adapterFunc.isDeclaration())
            {
                return;
            }

            mlir::SymbolTable::setSymbolVisibility(adapterOp, mlir::SymbolTable::Visibility::Public);
            // its call in `__any_invoke` returns what it returns (OwnedReturnConsumptionPass)
            adapterOp->setAttr(ANY_CALL_ADAPTER_ATTR_NAME, builder.getUnitAttr());
        }

        // for the type's descriptor (TypeDescriptorOpLowering): TYPE_DESCR_CALL
        mlir::NamedAttrList adapters;
        if (auto existing = theModule->getAttrOfType<mlir::DictionaryAttr>(ANY_CALL_ADAPTERS_ATTR_NAME))
        {
            adapters.append(existing.getValue());
        }

        adapters.set(std::to_string(hash), builder.getStringAttr(symbolRefOp.getIdentifierAttr().getValue()));
        theModule->setAttr(ANY_CALL_ADAPTERS_ATTR_NAME, adapters.getDictionary(builder.getContext()));
    }

    // `__any_check_function(a)`: a TypeError unless the box `a` holds a function
    mlir::LogicalResult MLIRGenImpl::mlirGenAnyCheckFunction(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = ".any_check_function";
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            std::string src = "function __any_check_function<T>(a: any): void {\n"
                              "if (typeof a != \"function\") " + throwTypeErrorSource("the value of type any is not a function") + "\n"
                              "}\n";

            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return mlir::failure();
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext checkGenContext(genContext);
        checkGenContext.typeAliasMap.insert_or_assign(".ANY_CHECK_T", getAnyType());

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(value);
        auto result = mlirGenCallExpression(location, funcRef,
                                            {nf.createTypeReferenceNode(nf.createIdentifier(S(".ANY_CHECK_T")).as<Node>())},
                                            operands, checkGenContext);
        return mlir::failed(result) ? mlir::failure() : mlir::success();
    }

    // The calls through a value in the specializations of a helper made from source (`___any_key<...>`,
    // `___any_invoke<...>`) are the adapter's (ANY_CALL_ADAPTER_CALL_ATTR_NAME). The helpers are functions of the
    // module's own, so only its top-level functions are looked at, and one marked already is passed over: walking
    // every op of the module after each `x[k]` or call of an `any` made a function of many of them quadratic
    // (binaryArithmeticControlFlowGraphNotTooLarge, 1300 lines: 45 s, near the sweep's time limit)
    void MLIRGenImpl::markAnyAdapterCalls(StringRef namePrefix)
    {
        for (auto funcOp : theModule.getOps<mlir_ts::FuncOp>())
        {
            if (!funcOp.getName().starts_with(namePrefix))
            {
                continue;
            }

            funcOp.walk([&](mlir_ts::CallIndirectOp callOp) {
                if (!callOp->hasAttr(ANY_CALL_ADAPTER_CALL_ATTR_NAME))
                {
                    callOp->setAttr(ANY_CALL_ADAPTER_CALL_ATTR_NAME, builder.getUnitAttr());
                }
            });
        }
    }

    // `a(x, y)` of `a: any`: `__any_invoke(a, [<any>x, <any>y])`, which calls the adapter of the function `a`
    // holds (TYPE_DESCR_CALL): the result is `any`, a value that is no function a TypeError
    ValueOrLogicalResult MLIRGenImpl::mlirGenAnyCall(mlir::Location location, mlir::Value callee, CallExpression callExpression,
                                                     const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> elements;
        for (auto argument : callExpression->arguments)
        {
            // (the array the arguments are passed in takes its elements: `f(...args)` of an `args: any[]`)
            if (argument == SyntaxKind::SpreadElement)
            {
                elements.push_back(argument);
                continue;
            }

            elements.push_back(nf.createAsExpression(argument, nf.createToken(SyntaxKind::AnyKeyword)));
        }

        auto argumentsArray = nf.createAsExpression(nf.createArrayLiteralExpression(elements, false),
                                                    nf.createArrayTypeNode(nf.createToken(SyntaxKind::AnyKeyword)));
        argumentsArray->pos = callExpression->pos;
        argumentsArray->_end = callExpression->_end;
        auto argumentsResult = mlirGen(argumentsArray.as<Expression>(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(argumentsResult)

        auto funcRef = anyInvokeFunction(location, genContext);
        if (!funcRef)
        {
            return mlir::failure();
        }

        GenContext invokeGenContext(genContext);
        invokeGenContext.typeAliasMap.insert_or_assign(".ANY_INVOKE_T", getAnyType());

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(callee);
        operands.push_back(V(argumentsResult));

        auto result = mlirGenCallExpression(location, funcRef,
                                            {nf.createTypeReferenceNode(nf.createIdentifier(S(".ANY_INVOKE_T")).as<Node>())},
                                            operands, invokeGenContext);

        // the one call through a value in `__any_invoke` is the adapter's: it returns what the adapter returns,
        // a box its caller owns (OwnedReturnConsumptionPass) - counted as a call of nothing known, it leaked
        markAnyAdapterCalls("___any_invoke<");

        return result;
    }

    mlir::Value MLIRGenImpl::anyInvokeFunction(mlir::Location location, const GenContext &genContext)
    {
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = ".any_invoke";
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            // `b`: `box` before `typeof` narrowed it
            std::string src = "function __any_invoke<T>(box: any, args: any[]): T {\n"
                              "const b = box;\n"
                              "if (typeof box != \"function\") " + throwTypeErrorSource("the value of type any called is not a function") + "\n"
                              "const call = __any_call_adapter(b);\n"
                              "if (call == null) " + throwTypeErrorSource("the function in the value of type any called has no adapter: its type can't be called through any") + "\n"
                              "return <T>(<(box: any, args: any[]) => any>call)(b, args);\n"
                              "}\n";

            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return mlir::Value();
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
        }

        return funcRef;
    }

    // `f as any` given where a function of another type is wanted (an array of `(...a: any[]) => void`, #2101): a function
    // of that type that calls the one in the box through its adapter, each argument cast to what it takes. Unboxed as it
    // was, it read its arguments out of the wrong places. One of the type itself is unboxed (the same function), and so is
    // one with no adapter, as before. None where the type is one no such function can be made for.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::castAnyToFunction(mlir::Location location, mlir::Type type, mlir::Value value,
                                                                       const GenContext &genContext)
    {
        // (an adapter's own cast is to the type of the function in the box)
        // (its arguments' are to what that function takes: `g(x => x * 3)` of a `g: any` gives a function of an `any` for one
        // of a number, #2797)
        auto isAdapterArgument = anyCallAdapterFunction && type != anyCallAdapterFunction;
        if ((isInHelperSource(location, genContext) && !isAdapterArgument) || mth.isGenericType(type)
            || !isa<mlir_ts::HybridFunctionType, mlir_ts::FunctionType>(type))
        {
            return std::nullopt;
        }

        auto inputs = mth.getParamsFromFuncRef(type);
        auto results = mth.getReturnsFromFuncRef(type);
        auto isVarArg = mth.getVarArgFromFuncRef(type);
        if ((!inputs.empty() && mth.isThisParamType(inputs.front()))
            || (isVarArg && (inputs.empty() || !isa<mlir_ts::ArrayType>(inputs.back())))
            // (an interface is held the same way whatever its name, and a class need not have declared the one the function in the
            // box takes: such a function is taken as it is)
            || llvm::any_of(inputs, [&](mlir::Type input) {
                   return !input || isa<mlir_ts::UnionType, mlir_ts::InterfaceType>(mth.stripOptionalType(input)); })
            || (!results.empty()
                && isa_and_nonnull<mlir_ts::UnionType, mlir_ts::NeverType, mlir_ts::InterfaceType>(mth.stripOptionalType(results.front()))))
        {
            return std::nullopt;
        }

        if (!anyInvokeFunction(location, genContext))
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto isVoid = results.empty() || isa<mlir_ts::VoidType>(results.front());
        auto helperName = "any_as_function_" + std::to_string(inputs.size()) + (isVarArg ? "_r" : "") + (isVoid ? "_v" : "");
        std::string typeParams = "R";
        std::string params;
        std::string taken;
        for (size_t index = 0; index < inputs.size(); index++)
        {
            auto number = std::to_string(index);
            auto isRest = isVarArg && index + 1 == inputs.size();
            typeParams += ", P" + number;
            params += (index ? ", " : "") + std::string(isRest ? "...__p" : "__p") + number + ": P" + number + (isRest ? "[]" : "");
            taken += isRest ? "for (const __e of __p" + number + ") __args.push(<any>__e);\n" : "__args.push(<any>__p" + number + ");\n";
        }

        auto source = "function __" + helperName + "<" + typeParams + ">(__f: any): (" + params + ") => " + (isVoid ? "void" : "R") + " {\n"
                      "return (" + params + "): " + (isVoid ? "void" : "R") + " => {\n"
                      "const __args: any[] = [];\n" + taken +
                      (isVoid ? "__any_invoke<any>(__f, __args);\n" : "return <R>__any_invoke<any>(__f, __args);\n") + "};\n}\n";
        auto helper = ensureSourceHelper(location, helperName, source, genContext);
        if (!helper)
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto adapter = builder.create<mlir_ts::AnyCallAdapterOp>(location, getOpaqueType(), value);
        auto noAdapter = mlirGenBinaryValues(location, SyntaxKind::EqualsEqualsToken, adapter,
                                             builder.create<mlir_ts::NullOp>(location, getNullType()), genContext);
        if (noAdapter.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto isOfType = builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), value, mlir::TypeAttr::get(type));
        auto asItIs = builder.create<mlir_ts::ArithmeticBinaryOp>(location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::BarToken),
                                                                  V(noAdapter), isOfType);
        return conditionalValue(location, asItIs,
            [&]() -> ValueOrLogicalResult { return V(builder.create<mlir_ts::CastOp>(location, type, value)); },
            [&](mlir::Type) -> ValueOrLogicalResult {
                NodeFactory nf(NodeFactoryFlags::None);
                GenContext helperGenContext(genContext);
                NodeArray<TypeNode> typeArguments;
                auto addTypeArgument = [&](const std::string &alias, mlir::Type argument) {
                    helperGenContext.typeAliasMap.insert_or_assign(alias, argument);
                    typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
                };
                addTypeArgument(".ANY_FUNCTION_R", isVoid ? mlir::Type(getAnyType()) : results.front());
                for (auto [index, input] : enumerate(inputs))
                {
                    auto isRest = isVarArg && index + 1 == inputs.size();
                    addTypeArgument(".ANY_FUNCTION_P" + std::to_string(index),
                                    isRest ? mlir::cast<mlir_ts::ArrayType>(input).getElementType() : input);
                }

                SmallVector<mlir::Value, 4> operands{value};
                auto made = mlirGenCallExpression(location, helper, typeArguments, operands, helperGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(made)
                markAnyAdapterCalls("___any_invoke<");
                return cast(location, type, V(made), genContext);
            });
    }

    // what the key of an adapter is: its `typeof` in `kt`, and in `isNumber` whether it is a number of any kind - a
    // number, a literal ("s32"), an array's length ("index"), a string's ("i32"), an f32... (`__is_number_tag`). A list of
    // the names, here and for a written value, left out 12 of the 17 (#2619)
    static const std::string anyKeyKindSource = "const kt = typeof key;\nconst isNumber = __is_number_tag(kt);\n";

    // what a write through `any` checks of the value first: a number, a string or a boolean key (or element) takes
    // a value of its kind - the conversion `any` makes (a string read as a number is 0) would write what was not
    // given. Objects are checked as they are unboxed. Empty for any other type.
    static std::string anyKeyValueKind(mlir::Type type)
    {
        if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(type))
        {
            auto kind = anyKeyValueKind(optionalType.getElementType());
            return kind.empty() ? kind : kind + " || vt == \"undefined\"";
        }

        if (type && isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type))
        {
            return "__is_number_tag(vt)";
        }

        if (type && isa<mlir_ts::StringType>(type))
        {
            return "vt == \"string\"";
        }

        if (type && isa<mlir_ts::BooleanType>(type))
        {
            return "vt == \"boolean\"";
        }

        return "";
    }

    static std::string anyKeyValueKindCheck(mlir::Type type, bool optional, const std::string &throwWrongKind)
    {
        auto kind = anyKeyValueKind(type);
        if (kind.empty())
        {
            return kind;
        }

        if (optional)
        {
            kind += " || vt == \"undefined\"";
        }

        return "const vt = typeof value; if (!(" + kind + ")) " + throwWrongKind + " ";
    }

    bool MLIRGenImpl::anyKeysOfType(mlir::Type type, SmallVector<std::string> &values, SmallVector<std::string> &methods,
                                    llvm::StringSet<> *optionals, llvm::StringSet<> *readOnly,
                                    llvm::StringMap<mlir::Type> *types)
    {
        llvm::StringSet<> seen;
        auto addKey = [&](SmallVector<std::string> &keys, StringRef name) {
            // the compiler's own fields (`.vtbl`, `.rtti`, a base), a private name, and a constructor are no keys
            if (name.empty() || name.starts_with(".") || name.starts_with("#") || name == "constructor")
            {
                return;
            }

            if (seen.insert(name).second)
            {
                keys.push_back(name.str());
            }
        };

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo)
            {
                return false;
            }

            // its public members: the adapter reads them as any code outside the class would
            std::function<void(ClassInfo::TypePtr)> walk = [&](ClassInfo::TypePtr info) {
                auto storageType = mlir::cast<mlir_ts::ClassStorageType>(info->classType.getStorageType());
                for (auto &field : keyOrderFields(storageType))
                {
                    // a base's storage, which a subclass's begins with, is no member (its id is the base's name)
                    if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                        name && field.accessLevel == mlir_ts::AccessLevel::Public &&
                        llvm::none_of(info->baseClasses, [&](auto &base) { return base->fullName == name.getValue(); }))
                    {
                        addKey(values, name.getValue());
                        if (types)
                        {
                            types->try_emplace(name.getValue(), field.type);
                        }

                        // (a class declares its fields: each one is there, `o?: T` as undefined, #2886)
                    }
                }

                for (auto &accessor : info->accessors)
                {
                    if (!accessor.isStatic && accessor.get && accessor.getAccessLevel == mlir_ts::AccessLevel::Public)
                    {
                        addKey(values, accessor.name);
                        // a getter with no public setter: a write through `any` is a TypeError
                        if (readOnly && !(accessor.set && accessor.setAccessLevel == mlir_ts::AccessLevel::Public))
                        {
                            readOnly->insert(accessor.name);
                        }

                        // what a write gives the setter: its value parameter's type
                        if (types && accessor.set && accessor.set.funcType.getNumInputs() > 0)
                        {
                            types->try_emplace(accessor.name, accessor.set.funcType.getInputs().back());
                        }
                    }
                }

                for (auto &method : info->methods)
                {
                    // an accessor's or an indexer's functions (`get_g`) are not methods of their own
                    auto isFunctionOf = [&](const FunctionEntry &entry) { return entry && entry.name == method.funcName; };
                    auto isAccessorOrIndexer =
                        llvm::any_of(info->accessors, [&](auto &accessor) { return isFunctionOf(accessor.get) || isFunctionOf(accessor.set); }) ||
                        llvm::any_of(info->indexes, [&](auto &index) { return isFunctionOf(index.get) || isFunctionOf(index.set); });
                    if (!method.isStatic && method.accessLevel == mlir_ts::AccessLevel::Public && !isAccessorOrIndexer)
                    {
                        addKey(methods, method.name);
                    }
                }

                for (auto &baseClass : info->baseClasses)
                {
                    walk(baseClass);
                }
            };

            walk(classInfo);
            return true;
        }

        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            if (!interfaceInfo)
            {
                return false;
            }

            std::function<void(InterfaceInfo::TypePtr)> walk = [&](InterfaceInfo::TypePtr info) {
                for (auto &field : info->fields)
                {
                    if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id))
                    {
                        addKey(values, name.getValue());
                        if (types)
                        {
                            types->try_emplace(name.getValue(), field.type);
                        }

                        if (field.isConditional && optionals)
                        {
                            optionals->insert(name.getValue());
                        }
                    }
                }

                for (auto &accessor : info->accessors)
                {
                    addKey(values, accessor.name);
                    if (readOnly && accessor.setMethod.empty())
                    {
                        readOnly->insert(accessor.name);
                    }
                }

                for (auto &method : info->methods)
                {
                    addKey(methods, method.name);
                }

                for (auto &extend : info->extends)
                {
                    if (extend.second)
                    {
                        walk(extend.second);
                    }
                }
            };

            walk(interfaceInfo);
            return true;
        }

        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(type))
        {
            SmallVector<std::string> keys;
            // (those that are symbols too: `p[sym]` reads one; they are left out of its keys)
            if (!forInFieldKeys(type, keys, true))
            {
                return false;
            }

            for (auto &key : keys)
            {
                addKey(values, key);
                // what a write through `any` gives the field (an object's is written: it is no copy, as a tuple is)
                if (types)
                {
                    if (auto fieldType = mth.getFieldTypeByFieldName(type, MLIRHelper::TupleFieldName(key, builder.getContext())))
                    {
                        types->try_emplace(key, fieldType);
                    }
                }

                // `o?: T` (a literal given to an interface has a place for each optional field it leaves out, #1799):
                // not there while it is not set - left out of `in`, `Object.keys` and `for...in`, as in JavaScript
                if (optionals && isOptionalField(type, key))
                {
                    optionals->insert(key);
                }
            }

            return true;
        }

        return false;
    }

    // The adapter of a tuple, class or interface type T whose keys are a, b, ... and methods m, ...:
    //
    //   function __any_keys_<hash><T>(box: any, op: number, key: any, value: any): any {
    //       const k = the key's text (a string, or a number's: a tuple's position), else
    //           return op == HAS ? <any>false : undefined;
    //       const o = <T>box;
    //       if (k == "a") return op == HAS ? <any>true : <any>o["a"];
    //       ...
    //       if (k == "m") { if (op == HAS) return <any>true; throw new TypeError(...); }
    //       return op == HAS ? <any>false : undefined;
    //   }
    //
    // and of an array type A, one generic for every array:
    //
    //   function __any_keys_array<A>(box: any, op: number, key: any, value: any): any {
    //       a number key in range its element, "length" its length, anything else undefined
    //   }
    //
    // instantiated for T: what a key reads is boxed as any value is. The keys are those of the type the value
    // had when it was boxed (a Derived boxed as a Base has a Base's), and a class's public ones only. A method is there for `in`, but reading one
    // is a TypeError (a method read off its object is not a value here). Not for -mm=own, as calls of `any` are
    // not. Whatever fails leaves the type without one, and a key read through it a TypeError.
    void MLIRGenImpl::ensureAnyKeysAdapter(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        // Asked from code of the discovery pass or of the scratch module: that code is thrown away with its module,
        // and what stays is generated again and asks again. The request outlived it. A helper made there from
        // source has a context of its own (parsePartialStatements), neither partial nor a dummy run, so its
        // `throw new RangeError` asked for RangeError's adapter in every program whose library has a generic class
        // with an indexed store: the adapter reads any key, so it brought the any-to-text helper, the property
        // reader, the unboxing helpers and TypeError's adapter - some forty helper functions in a program that
        // prints one line (#2471)
        if (discoveryDepth > 0 || (tempModule && theModule == tempModule))
        {
            return;
        }

        // a class boxed is read by name: its member table has its members (MLIRGenMemberTable.cpp)
        if (!genContext.allowPartialResolve)
        {
            requestMemberTable(type);
        }

        if (compileOptions.memoryModel == MemoryModelOwn || genContext.allowPartialResolve || mth.isGenericType(type))
        {
            return;
        }

        // made once the module's statements are (makePendingAnyKeysAdapters), not here: here is the middle of
        // whatever boxed it - an arrow function, a generic instantiated while its arguments are inferred, another
        // adapter - and an adapter made inside one was made twice, or used a value of the function around it
        anyKeysAdaptersPending.push_back({location, type});
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenReadHeldObject(mlir::Location location, CallExpression callExpression,
                                                            const GenContext &genContext)
    {
        if (callExpression->typeArguments.size() != 1 || callExpression->arguments.size() != 2 ||
            callExpression->arguments[1] != SyntaxKind::Identifier)
        {
            emitError(location) << TSLANG_CODE(20869) << "'__read_held_object' takes the type of its result, an interface value and a function's name";
            return mlir::failure();
        }

        auto resultType = getType(callExpression->typeArguments.front(), genContext);
        auto object = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(object)
        // `I | null`, one value with no tag, is its I
        auto held = V(object);
        mlir::Type baseType;
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(held.getType());
            unionType && !mth.isUnionTypeNeedsTag(location, unionType, baseType) && isa_and_nonnull<mlir_ts::InterfaceType>(baseType))
        {
            held = builder.create<mlir_ts::CastOp>(location, baseType, held);
        }

        mlir::Type interfaceType = held.getType();
        auto interfaceInfo = isa<mlir_ts::InterfaceType>(interfaceType)
            ? getInterfaceInfoByFullName(mlir::cast<mlir_ts::InterfaceType>(interfaceType).getName().getValue())
            : InterfaceInfo::TypePtr();
        // ...and a union's is one of its interfaces: the function asks which one. A type that has none is accepted too, for
        // generic code: `typeof value == "interface"` of a `number | { a: number }` is made, and never true
        // (so is the `any` of a key known at run time only, `f(value[key])` of a generic f: an `any` holds no interface)
        auto isAnyOfGeneric = isa<mlir_ts::AnyType>(interfaceType) && !genContext.typeParamsWithArgs.empty();
        if ((!interfaceInfo && !isAnyOfGeneric && isa<mlir_ts::InterfaceType, mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::OpaqueType>(interfaceType)) ||
            !resultType)
        {
            emitError(location) << TSLANG_CODE(20870) << "'__read_held_object' takes an interface value, not one of type '" << to_print(held.getType()) << "'";
            return mlir::failure();
        }

        auto readerName = MLIRHelper::getName(callExpression->arguments[1].as<Identifier>());
        auto readerNamespace = currentNamespace;
        while (readerNamespace->isFunctionNamespace)
        {
            readerNamespace = readerNamespace->parentNamespace;
        }

        auto declared = heldObjectFunction({"", readerName, readerNamespace, interfaceInfo, interfaceType, resultType, location, mlir::Type()});
        auto funcRef = builder.create<mlir_ts::SymbolRefOp>(
            location, getFunctionType({interfaceType}, {resultType}, false), declared);
        SmallVector<mlir::Value, 4> operands{held};
        return mlirGenCallExpression(location, funcRef, {}, operands, genContext);
    }

    // the declaration that stands for the function of the call until makeHeldObjectCalls makes it
    mlir::FlatSymbolRefAttr MLIRGenImpl::heldObjectFunction(HeldObjectCall call)
    {
        while (call.readerNamespace->isFunctionNamespace)
        {
            call.readerNamespace = call.readerNamespace->parentNamespace;
        }

        auto known = llvm::find_if(heldObjectCalls, [&](auto &other) {
            return other.interfaceType == call.interfaceType && other.resultType == call.resultType && other.readerName == call.readerName &&
                   other.readerNamespace == call.readerNamespace && other.viewedAs == call.viewedAs && other.key == call.key &&
                   other.withKey == call.withKey;
        });
        if (known == heldObjectCalls.end())
        {
            call.declaredName = ".held_object_declared_" + std::to_string(heldObjectCalls.size());
            heldObjectCalls.push_back(call);
            known = std::prev(heldObjectCalls.end());
        }

        // (asked of the module: its index still has one that makeHeldObjectCalls erased)
        if (!theModule.lookupSymbol(known->declaredName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            auto funcOp = mlir_ts::FuncOp::create(mlir::UnknownLoc::get(builder.getContext()), known->declaredName,
                                                  getFunctionType({call.interfaceType}, {call.resultType}, false));
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        return mlir::FlatSymbolRefAttr::get(builder.getContext(), known->declaredName);
    }

    mlir::Value MLIRGenImpl::callHeldObjectFunction(mlir::Location location, mlir::Value value, mlir::Type resultType,
                                                    mlir::FlatSymbolRefAttr name)
    {
        auto funcRef = builder.create<mlir_ts::SymbolRefOp>(location, getFunctionType({value.getType()}, {resultType}, false), name);
        return builder.create<mlir_ts::CallIndirectOp>(location, funcRef, mlir::ValueRange{value}).getResult(0);
    }

    bool MLIRGenImpl::hasOtherInterface(mlir_ts::UnionType unionType, ArrayRef<mlir::Type> besides)
    {
        return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
            return isa<mlir_ts::InterfaceType>(member) && !llvm::is_contained(besides, member); });
    }

    mlir::Value MLIRGenImpl::heldObjectHasKey(mlir::Location location, mlir::Value value, mlir::StringAttr key,
                                              ArrayRef<mlir::Type> withKey)
    {
        auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(value.getType());
        auto interfaceInfo = interfaceType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : InterfaceInfo::TypePtr();
        HeldObjectCall call{"", "", currentNamespace, interfaceInfo, value.getType(), getBooleanType(), location, mlir::Type(), key,
                            SmallVector<mlir::Type>(withKey.begin(), withKey.end())};
        return callHeldObjectFunction(location, value, getBooleanType(), heldObjectFunction(call));
    }

    mlir::Value MLIRGenImpl::unionValueAsInterface(mlir::Location location, mlir::Value unionValue, mlir_ts::InterfaceType interfaceType)
    {
        auto valueOp = builder.create<mlir_ts::GetValueFromUnionOp>(location, interfaceType, unionValue);
        auto unionType = mlir::cast<mlir_ts::UnionType>(unionValue.getType());
        mlir::Type baseType;
        if (hasOtherInterface(unionType, {interfaceType}) && mth.isUnionTypeNeedsTag(location, unionType, baseType))
        {
            HeldObjectCall call{"", "", currentNamespace, InterfaceInfo::TypePtr(), unionType, getOpaqueType(), location, interfaceType,
                                mlir::StringAttr(), {}};
            valueOp->setAttr(INTERFACE_HELD_VTABLE_ATTR_NAME, heldObjectFunction(call));
        }

        return valueOp;
    }

    mlir::Value MLIRGenImpl::unionValueAsSubset(mlir::Location location, mlir::Value unionValue, mlir_ts::UnionType subset)
    {
        mlir::Value value = builder.create<mlir_ts::CastOp>(location, subset, unionValue);
        auto unionType = dyn_cast<mlir_ts::UnionType>(unionValue.getType());
        mlir::Type baseType;
        if (!unionType || !hasOtherInterface(unionType, subset.getTypes()) || !mth.isUnionTypeNeedsTag(location, unionType, baseType)
            || !mth.isUnionTypeNeedsTag(location, subset, baseType))
        {
            return value;
        }

        // the tag of a member left out: the object is given the tag of the first one of the rest that it is too
        for (auto member : llvm::reverse(subset.getTypes()))
        {
            auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(member);
            if (!interfaceType)
            {
                continue;
            }

            HeldObjectCall call{"", "", currentNamespace, InterfaceInfo::TypePtr(), unionType, getBooleanType(), location, interfaceType,
                                mlir::StringAttr(), SmallVector<mlir::Type>(subset.getTypes().begin(), subset.getTypes().end())};
            auto isSeenAs = callHeldObjectFunction(location, unionValue, getBooleanType(), heldObjectFunction(call));
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{subset}, isSeenAs, true);
            mlir::OpBuilder::InsertionGuard insertionGuard(builder);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto seen = unionValueAsInterface(location, unionValue, interfaceType);
            mlir::Value retagged = builder.create<mlir_ts::CastOp>(location, subset, seen);
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{retagged});
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{value});
            value = ifOp.getResult(0);
        }

        return value;
    }

    mlir::Type MLIRGenImpl::integersAsNumbers(mlir::Type type)
    {
        if (type == builder.getIntegerType(32, true))
        {
            return getNumberType();
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            return getArrayType(integersAsNumbers(arrayType.getElementType()));
        }

        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            auto elementType = integersAsNumbers(constArrayType.getElementType());
            return elementType == constArrayType.getElementType() ? type : mlir::Type(getArrayType(elementType));
        }

        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type))
        {
            SmallVector<mlir_ts::FieldInfo> fields(mlir::cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(type)).getFields());
            auto widened = false;
            for (auto &field : fields)
            {
                auto wideType = integersAsNumbers(field.type);
                widened |= wideType != field.type;
                field.type = wideType;
            }

            return widened ? mlir::Type(getTupleType(fields)) : type;
        }

        return type;
    }

    bool MLIRGenImpl::isSeenAsItIs(mlir::Location location, mlir::Type type, mlir::Type interfaceType, const GenContext &genContext)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(mlir::cast<mlir_ts::InterfaceType>(interfaceType).getName().getValue());
        auto tupleType = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(type));
        mlir::ScopedDiagnosticHandler quietErrors(builder.getContext(), [](mlir::Diagnostic &) {});
        return (!tupleType || (interfaceInfo && mlir::succeeded(mth.canCastTupleToInterface(location, tupleType, interfaceInfo, true))))
            && castCompiles(location, type, interfaceType, genContext);
    }

    void MLIRGenImpl::typesAskedFor(const HeldObjectCall &call, SmallVectorImpl<mlir::Type> &types, SmallVectorImpl<mlir::Type> &heldBy,
                                    const GenContext &genContext)
    {
        SmallVector<mlir::Type> members{call.interfaceType};
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(call.interfaceType))
        {
            members.assign(unionType.getTypes().begin(), unionType.getTypes().end());
        }

        auto mayHaveKey = [&](mlir::Type type) {
            if (isa<mlir_ts::ClassType>(type))
            {
                return withScopeHasProperty(type, call.key.getValue());
            }

            auto tupleType = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(type));
            return tupleType && tupleType.getIndex(call.key) >= 0;
        };
        for (auto member : members)
        {
            auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(member);
            auto interfaceInfo = interfaceType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : InterfaceInfo::TypePtr();
            if (!interfaceInfo || member == call.viewedAs || llvm::is_contained(call.withKey, member))
            {
                continue;
            }

            for (auto type : typesHeldBy(interfaceInfo))
            {
                if (call.key ? mayHaveKey(type) : castCompiles(call.location, type, call.viewedAs, genContext))
                {
                    types.push_back(type);
                    heldBy.push_back(member);
                }
            }
        }
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenHeldVTable(mlir::Location location, CallExpression callExpression, const GenContext &genContext)
    {
        if (callExpression->typeArguments.size() == 1)
        {
            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            return V(builder.create<mlir_ts::CastOp>(location, getOpaqueType(), nullValue));
        }

        auto type = getType(callExpression->typeArguments[0], genContext);
        auto interfaceType = getType(callExpression->typeArguments[1], genContext);
        auto object = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(object)
        auto thisPtr = builder.create<mlir_ts::ExtractInterfaceThisOp>(location, getOpaqueType(), V(object));
        // (a member the object lacks is none that is read: makeHeldObjectCalls. Its slot is as an optional one's)
        auto missing = missingMembers(type, interfaceType);
        MissingAsOptional missingAsOptional(*this, missing);
        CAST_A(viewed, location, interfaceType, builder.create<mlir_ts::CastOp>(location, type, thisPtr), genContext);
        return V(builder.create<mlir_ts::ExtractInterfaceVTableOp>(location, getOpaqueType(), viewed));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenSeenAs(mlir::Location location, CallExpression callExpression, const GenContext &genContext)
    {
        auto interfaceType = getType(callExpression->typeArguments.front(), genContext);
        auto object = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(object)
        auto castOp = builder.create<mlir_ts::CastOp>(location, interfaceType, V(object));
        if (!genContext.allowPartialResolve)
        {
            HeldObjectCall call{"", "", currentNamespace, InterfaceInfo::TypePtr(), V(object).getType(), getOpaqueType(), location, interfaceType,
                                mlir::StringAttr(), {}};
            castOp->setAttr(INTERFACE_HELD_VTABLE_ATTR_NAME, heldObjectFunction(call));
        }

        return V(castOp);
    }

    // the members that `interfaceType` requires and an object of `type` does not have
    SmallVector<MLIRGenImpl::MissingMember> MLIRGenImpl::missingMembers(mlir::Type type, mlir::Type interfaceType)
    {
        auto tupleType = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(type));
        auto has = [&](mlir::StringAttr name) {
            return tupleType ? tupleType.getIndex(name) >= 0 : withScopeHasProperty(type, name.getValue());
        };
        SmallVector<MissingMember> missing;
        std::function<void(InterfaceInfo::TypePtr)> addOf = [&](InterfaceInfo::TypePtr info) {
            if (!info)
            {
                return;
            }

            for (auto &extent : info->extends)
            {
                addOf(std::get<1>(extent));
            }

            for (auto &field : info->fields)
            {
                if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id); name && !field.isConditional && !has(name))
                {
                    missing.push_back({name, &field.isConditional});
                }
            }

            for (auto &method : info->methods)
            {
                if (auto name = builder.getStringAttr(method.name); !method.isConditional && !has(name))
                {
                    missing.push_back({name, &method.isConditional});
                }
            }
        };
        addOf(getInterfaceInfoByFullName(mlir::cast<mlir_ts::InterfaceType>(interfaceType).getName().getValue()));
        return missing;
    }

    // the members read or written through any interface in the module
    llvm::DenseSet<mlir::Attribute> MLIRGenImpl::membersReadByInterface()
    {
        llvm::DenseSet<mlir::Attribute> names;
        theModule.walk([&](mlir_ts::InterfaceSymbolRefOp op) { names.insert(op.getIdentifierAttr()); });
        return names;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenHeldObjectAs(mlir::Location location, CallExpression callExpression, bool isTest,
                                                          const GenContext &genContext)
    {
        auto type = getType(callExpression->typeArguments.front(), genContext);
        auto object = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(object)
        if (isa<mlir_ts::UnionType>(V(object).getType()))
        {
            if (!isTest)
            {
                return V(builder.create<mlir_ts::GetValueFromUnionOp>(location, type, V(object)));
            }

            auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), V(object));
            return V(builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(type)));
        }

        if (!isTest)
        {
            auto thisPtr = builder.create<mlir_ts::ExtractInterfaceThisOp>(location, getOpaqueType(), V(object));
            return V(builder.create<mlir_ts::CastOp>(location, type, thisPtr));
        }

        // a class's object says which class it is of, also one held as its base; any other its type's tag
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto classRefVal = builder.create<mlir_ts::ClassRefOp>(
                location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
            return mlirGenInstanceOfInterface(location, V(object), classRefVal, genContext);
        }

        auto box = builder.create<mlir_ts::InterfaceObjectBoxOp>(location, getAnyType(), V(object));
        auto tag = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), box);
        return V(builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(type)));
    }

    // The types of the objects a value of the interface can hold here: what is made a value of it, or of an interface that
    // extends it or is cast to it. A class comes before its bases, whose objects its own are too.
    SmallVector<mlir::Type> MLIRGenImpl::typesHeldBy(InterfaceInfo::TypePtr interfaceInfo)
    {
        auto isSeenAs = [&](InterfaceInfo::TypePtr made) {
            llvm::SmallPtrSet<InterfaceInfo *, 8> seen;
            SmallVector<InterfaceInfo::TypePtr> reached{made};
            while (!reached.empty())
            {
                auto current = reached.pop_back_val();
                if (!seen.insert(current.get()).second)
                {
                    continue;
                }

                if (current->isOrExtends(interfaceInfo.get()))
                {
                    return true;
                }

                for (auto &[from, to] : interfaceCasts)
                {
                    if (current->isOrExtends(from.get()))
                    {
                        reached.push_back(to);
                    }
                }
            }

            return false;
        };

        SmallVector<mlir::Type> types;
        for (auto &[made, madeOf] : heldObjectTypes)
        {
            auto type = TypeOfOpHelper::typeOfBaseType(madeOf);
            if (llvm::is_contained(types, type) || !isSeenAs(made))
            {
                continue;
            }

            auto classType = dyn_cast<mlir_ts::ClassType>(type);
            auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            auto base = llvm::find_if(types, [&](mlir::Type other) {
                auto otherClassType = dyn_cast<mlir_ts::ClassType>(other);
                return classInfo && otherClassType && classInfo->hasBase(otherClassType);
            });
            types.insert(base, type);
        }

        return types;
    }

    mlir::LogicalResult MLIRGenImpl::makeHeldObjectCalls(const GenContext &genContext)
    {
        // a function made may read another interface (a field's), and its code make values of one of those before it: again
        // until what each can hold is what it was made for
        SmallVector<std::pair<size_t, std::string>> made;
        std::optional<llvm::DenseSet<mlir::Attribute>> readByInterface;
        for (auto changed = true; changed;)
        {
            changed = false;
            for (size_t index = 0; index < heldObjectCalls.size(); index++)
            {
                auto call = heldObjectCalls[index];
                if (!theModule.lookupSymbol(call.declaredName))
                {
                    // met only while types were looked for
                    continue;
                }

                SmallVector<mlir::Type> types;
                // the interface each is held by: of a union, which member
                SmallVector<mlir::Type> heldBy;
                if (call.key || (call.viewedAs && isa<mlir_ts::UnionType>(call.interfaceType)))
                {
                    typesAskedFor(call, types, heldBy, genContext);
                }
                else if (call.interfaceInfo)
                {
                    types = typesHeldBy(call.interfaceInfo);
                }
                // what an `any` held, a value of some interface: a class was asked for before (castAnyToInterface)
                else if (call.viewedAs)
                {
                    for (auto &[made, madeOf] : heldObjectTypes)
                    {
                        auto type = TypeOfOpHelper::typeOfBaseType(madeOf);
                        if (!isa<mlir_ts::ClassType>(type) && !llvm::is_contained(types, type))
                        {
                            types.push_back(type);
                        }
                    }
                }
                else if (auto unionType = dyn_cast<mlir_ts::UnionType>(call.interfaceType))
                {
                    llvm::copy_if(unionType.getTypes(), std::back_inserter(types),
                                  [](mlir::Type member) { return isa<mlir_ts::InterfaceType>(member); });
                }

                if (made.size() <= index)
                {
                    made.resize(index + 1);
                }

                if (!made[index].second.empty() && made[index].first == types.size())
                {
                    continue;
                }

                changed = true;

                auto name = "held_object_" + std::to_string(index) + "_" + std::to_string(heldObjectFunctionsMade++);
                std::string typeParameters = call.viewedAs ? "I, R, V" : "I, R";
                std::string body;
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<TypeNode> typeArguments;
                GenContext callGenContext(genContext);
                auto addTypeArgument = [&](StringRef alias, mlir::Type type) {
                    callGenContext.typeAliasMap.insert_or_assign(alias, type);
                    typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias.str())).as<Node>()));
                };
                addTypeArgument(".HELD_I", call.interfaceType);
                addTypeArgument(".HELD_R", call.resultType);
                if (call.viewedAs)
                {
                    addTypeArgument(".HELD_V", call.viewedAs);
                }

                SmallVector<std::string> aliases;
                for (auto [position, type] : llvm::enumerate(types))
                {
                    aliases.push_back(".HELD_T" + std::to_string(position));
                }

                // an object that lacks a member the interface requires is seen as it while nothing in the program reads that member
                // (a Ball given as a Tube, for its diameter): a read of it was a crash (#2929).
                // One that has a member of another type (an int[] for a number[]) can't be read as the interface where it is, and a
                // copy would not be it. (An object of a type not known here is seen as it was)
                auto viewOf = [&](mlir::Type type, std::string vtable) {
                    auto missing = missingMembers(type, call.viewedAs);
                    if (!missing.empty() && !readByInterface)
                    {
                        readByInterface = membersReadByInterface();
                    }

                    for (auto &member : missing)
                    {
                        if (readByInterface->contains(member.name))
                        {
                            return throwTypeErrorSource("the object can't be seen as '" + to_print(call.viewedAs) + "': it has no '"
                                                        + member.name.getValue().str() + "'");
                        }
                    }

                    MissingAsOptional missingAsOptional(*this, missing);
                    return isSeenAsItIs(call.location, type, call.viewedAs, genContext)
                        ? "return " + vtable + ";"
                        : throwTypeErrorSource("the object can't be seen as '" + to_print(call.viewedAs) + "': a field of it has another type");
                };
                for (auto [position, type] : llvm::enumerate(types))
                {
                    auto typeParameter = "T" + std::to_string(position);
                    typeParameters += ", " + typeParameter;
                    if (!heldBy.empty())
                    {
                        // (the object has the key and is none of the union's types that name it: which one it is can't be said)
                        auto isOneWithKey = call.withKey.empty() || llvm::any_of(call.withKey, [&](mlir::Type member) {
                            return isa<mlir_ts::InterfaceType>(member) && isSeenAsItIs(call.location, type, member, genContext); });
                        auto isOfUnion = isa<mlir_ts::UnionType>(call.interfaceType);
                        auto member = "M" + std::to_string(position);
                        auto held = isOfUnion ? "__held_as<" + member + ">(i)" : std::string("i");
                        auto test = (isOfUnion ? "__is_held<" + member + ">(i) && " : std::string()) + "__is_held<" + typeParameter + ">(" + held + ")";
                        addTypeArgument(aliases[position], type);
                        if (isOfUnion)
                        {
                            typeParameters += ", " + member;
                            addTypeArgument(".HELD_M" + std::to_string(position), heldBy[position]);
                        }

                        if (!call.key)
                        {
                            body += "if (" + test + ") { " + viewOf(type, call.resultType == getBooleanType() ? std::string("true")
                                        : "__held_vtable<" + typeParameter + ", V>(" + held + ")") + " }\n";
                            continue;
                        }

                        std::string key;
                        for (auto character : call.key.getValue())
                        {
                            key += character == '"' || character == '\\' ? std::string("\\") + character
                                 : character == '\n'                     ? std::string("\\n")
                                 : character == '\r'                     ? std::string("\\r")
                                                                         : std::string(1, character);
                        }

                        body += "if (" + test + ") { if (\"" + key + "\" in __held_as<" + typeParameter + ">(" + held + ")) " +
                                (isOneWithKey ? std::string("return true;")
                                              : throwTypeErrorSource("the object has '" + key + "', but is none of the union's types that do")) + " }\n";
                        continue;
                    }

                    body += "if (__is_held<" + typeParameter + ">(i)) { " +
                            (call.viewedAs ? viewOf(type, "__held_vtable<" + typeParameter + ", V>(i)")
                                           : "return " + call.readerName + "(__held_as<" + typeParameter + ">(i));") + " }\n";
                    addTypeArgument(aliases[position], type);
                }

                auto src = "function __" + name + "<" + typeParameters + ">(i: I): R {\n" + body +
                           (call.key || call.resultType == getBooleanType() && call.viewedAs ? std::string("return false;")
                            : call.viewedAs ? std::string("return __held_vtable<R>(i);")
                                          : throwTypeErrorSource("the type of the object in the interface value is not known: it was made in another module")) +
                           "\n}\n";

                mlir::OpBuilder::InsertionGuard insertionGuard(builder);
                MLIRValueGuard<bool> declarationModeGuard(declarationMode);
                declarationMode = false;
                MLIRNamespaceGuard namespaceGuard(currentNamespace);
                currentNamespace = call.readerNamespace;
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = call.location;
                GenContext emptyContext{};
                if (mlir::failed(parsePartialStatements(stows(src), emptyContext, /*useRootNamesapce=*/false, false, false,
                                                        /*helper=*/true)))
                {
                    return mlir::failure();
                }

                auto funcRef = resolveIdentifier(call.location, "." + name, callGenContext);
                if (!funcRef)
                {
                    return mlir::failure();
                }

                SmallVector<mlir::Value, 4> noOperands;
                auto instance = mlirGenSpecialized(call.location, funcRef, typeArguments, noOperands, callGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(instance)
                auto symbolRefOp = V(instance).getDefiningOp<mlir_ts::SymbolRefOp>();
                if (!symbolRefOp)
                {
                    return mlir::failure();
                }

                made[index] = {types.size(), symbolRefOp.getIdentifier().str()};
            }
        }

        for (auto [index, madeFor] : llvm::enumerate(made))
        {
            auto declared = madeFor.second.empty() ? nullptr : theModule.lookupSymbol(heldObjectCalls[index].declaredName);
            if (!declared)
            {
                continue;
            }

            if (mlir::failed(mlir::SymbolTable::replaceAllSymbolUses(
                    builder.getStringAttr(heldObjectCalls[index].declaredName), builder.getStringAttr(madeFor.second), theModule)))
            {
                return mlir::failure();
            }

            declared->erase();
        }

        return mlir::success();
    }

    // the address of the function of a function value: a closure's is beside its captures. Null for any other value
    mlir::Value MLIRGenImpl::functionAddress(mlir::Location location, mlir::Value value)
    {
        auto type = value.getType();
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            if (!llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::FunctionType>(member); }))
            {
                return mlir::Value();
            }

            type = unionType.getTypes().front();
            value = builder.create<mlir_ts::CastOp>(location, type, value);
        }
        else if (isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type))
        {
            value = builder.create<mlir_ts::GetMethodOp>(location, mth.GetFunctionType(type), value);
        }
        else if (!isa<mlir_ts::FunctionType>(type))
        {
            return mlir::Value();
        }

        return functionAddressForItself(location, value);
    }

    mlir::Value MLIRGenImpl::functionNameText(mlir::Location location, mlir::Value value)
    {
        auto address = functionAddress(location, value);
        if (!address)
        {
            return mlir::Value();
        }

        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(FUNCTION_NAME_TEXT);
        if (!funcOp)
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            funcOp = mlir_ts::FuncOp::create(mlir::UnknownLoc::get(builder.getContext()), FUNCTION_NAME_TEXT,
                                             getFunctionType({getOpaqueType()}, {getStringType()}, false));
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        return builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{address}).getResult(0);
    }

    mlir::Value MLIRGenImpl::functionLengthAtRunTime(mlir::Location location, mlir::Value value)
    {
        auto funcType = mth.GetFunctionType(value.getType());
        auto address = funcType ? functionAddress(location, value) : mlir::Value();
        if (!address)
        {
            return mlir::Value();
        }

        auto numberType = getNumberType();
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(FUNCTION_LENGTH_NAME);
        if (!funcOp)
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            funcOp = mlir_ts::FuncOp::create(mlir::UnknownLoc::get(builder.getContext()), FUNCTION_LENGTH_NAME,
                                             getFunctionType({getOpaqueType(), numberType}, {numberType}, false));
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        auto inputs = funcType.getInputs();
        if (isa<mlir_ts::BoundFunctionType>(value.getType()) && !inputs.empty())
        {
            inputs = inputs.drop_front();
        }

        auto ofType = builder.create<mlir_ts::ConstantOp>(
            location, numberType, builder.getF64FloatAttr(functionLengthOf(inputs, funcType.isVarArg())));
        return builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{address, ofType}).getResult(0);
    }

    void MLIRGenImpl::chooseByFunctionAddress(mlir::Location location, mlir::Value address, mlir::Value result,
                                              llvm::function_ref<bool(StringRef)> has,
                                              llvm::function_ref<mlir::Value(StringRef)> valueOf)
    {
        // the functions taken as values: one only called is not kept for its name
        llvm::MapVector<mlir::StringAttr, mlir::Type> taken;
        theModule.walk([&](mlir_ts::SymbolRefOp symbolRefOp) {
            auto name = symbolRefOp.getIdentifierAttr().getAttr();
            auto onlyCalled = llvm::all_of(symbolRefOp->getUses(), [](mlir::OpOperand &use) {
                return isa<mlir_ts::CallIndirectOp>(use.getOwner()) && use.getOperandNumber() == 0;
            });
            if (!onlyCalled && has(name.getValue()) && isa<mlir_ts::FunctionType>(symbolRefOp.getType())
                && theModule.lookupSymbol<mlir_ts::FuncOp>(name))
            {
                taken.insert({name, symbolRefOp.getType()});
            }
        });

        for (auto &[symbol, type] : taken)
        {
            auto function = builder.create<mlir_ts::SymbolRefOp>(location, type, mlir::FlatSymbolRefAttr::get(symbol));
            auto ofFunction = functionAddressForItself(location, function);
            auto same = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                                                 builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken),
                                                                 address, ofFunction);
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{}, same, false);
            mlir::OpBuilder::InsertionGuard thenGuard(builder);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            builder.create<mlir_ts::StoreOp>(location, valueOf(symbol.getValue()), result);
        }
    }

    void MLIRGenImpl::makeFunctionNameText()
    {
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(FUNCTION_NAME_TEXT);
        if (!funcOp || !funcOp.getBody().empty())
        {
            return;
        }

        mlir::OpBuilder::InsertionGuard guard(builder);
        auto location = funcOp->getLoc();
        auto stringType = getStringType();
        auto &entryBlock = *funcOp.addEntryBlock();
        builder.setInsertionPointToStart(&entryBlock);
        auto entryOp = builder.create<mlir_ts::EntryOp>(location, mlir_ts::RefType::get(stringType));
        auto textOf = [&](StringRef text) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(text));
        };

        builder.create<mlir_ts::StoreOp>(location, textOf("[Function (anonymous)]"), entryOp.getReference());
        chooseByFunctionAddress(location, entryBlock.getArgument(0), entryOp.getReference(),
            [&](StringRef name) { return functionNames.contains(name); },
            [&](StringRef name) { return textOf("[Function: " + functionNames[name] + "]"); });
        builder.create<mlir_ts::ExitOp>(location, entryOp.getReference());
    }

    void MLIRGenImpl::makeFunctionLength()
    {
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(FUNCTION_LENGTH_NAME);
        if (!funcOp || !funcOp.getBody().empty())
        {
            return;
        }

        mlir::OpBuilder::InsertionGuard guard(builder);
        auto location = funcOp->getLoc();
        auto numberType = getNumberType();
        auto &entryBlock = *funcOp.addEntryBlock();
        builder.setInsertionPointToStart(&entryBlock);
        auto entryOp = builder.create<mlir_ts::EntryOp>(location, mlir_ts::RefType::get(numberType));
        builder.create<mlir_ts::StoreOp>(location, entryBlock.getArgument(1), entryOp.getReference());
        chooseByFunctionAddress(location, entryBlock.getArgument(0), entryOp.getReference(),
            [&](StringRef name) { return functionLengths.contains(name); },
            [&](StringRef name) -> mlir::Value {
                return builder.create<mlir_ts::ConstantOp>(location, numberType, builder.getF64FloatAttr(functionLengths[name]));
            });
        builder.create<mlir_ts::ExitOp>(location, entryOp.getReference());
    }

    void MLIRGenImpl::makePendingAnyKeysAdapters(const GenContext &genContext)
    {
        // an adapter boxes what it reads, which may add more
        while (!anyKeysAdaptersPending.empty())
        {
            auto [location, type] = anyKeysAdaptersPending.pop_back_val();
            makeAnyKeysAdapter(location, type, genContext);

            // an interface's asks the one of the object it holds
            interfaceKeysRead = interfaceKeysRead || isa<mlir_ts::InterfaceType>(type);
            if (interfaceKeysRead)
            {
                for (auto implementer : interfaceImplementers.takeVector())
                {
                    ensureAnyKeysAdapter(location, implementer, genContext);
                }
            }
        }
    }

    // as the specialization of `.any_keys_<hash>` for the type is named (appendSpecializedTypeNames)
    std::string MLIRGenImpl::anyKeysAdapterSymbolName(mlir::Type type)
    {
        auto name = ".any_keys_" + std::to_string(MLIRHelper::hashOfType(type)) + "<";
        appendTypeToSymbolName(name, type);
        name.append(">");
        return name;
    }

    // Error or a class derived from it
    static bool isErrorClass(const ClassInfo::TypePtr &classInfo)
    {
        return classInfo->fullName == "Error" || llvm::any_of(classInfo->baseClasses, isErrorClass);
    }

    bool MLIRGenImpl::takeLibraryKeysAdapter(mlir::Type type)
    {
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        if (!classType || compileOptions.libraryKeysAdapters.empty())
        {
            return false;
        }

        // by where the class is declared, never by its name alone: a program has a `TypeError` of its own in a namespace
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        return classInfo && classInfo->fromDefaultLib && isErrorClass(classInfo) &&
               compileOptions.libraryKeysAdapters.count(anyKeysAdapterSymbolName(type)) > 0;
    }

    void MLIRGenImpl::requestMemberTablesOfTakenAdapter()
    {
        // What the helpers of every such adapter throw, and so box, here if they were made here (throwTypeErrorSource; an
        // array's bounds check). The library's own boxes are its module's: a subclass here of either is known by its
        // member table alone, as is one in another module of the program, by what this one says it reads
        // (VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME).
        for (auto *name : {"TypeError", "RangeError"})
        {
            if (auto classInfo = getClassInfoByFullName(name); classInfo && classInfo->fromDefaultLib)
            {
                requestMemberTable(classInfo->classType);
            }
        }
    }

    void MLIRGenImpl::makeLibraryErrorAdapters(mlir::Location location, const GenContext &genContext)
    {
        // Not asked by whether Error is exported: the static library is built with --export=none. A program with an
        // Error of its own and no default library is no library, and is not made to compile adapters nothing takes.
        if (!compileOptions.noDefaultLib || compileOptions.memoryModel == MemoryModelOwn || compileOptions.isExecutable ||
            compileOptions.isJit)
        {
            return;
        }

        auto errorInfo = getClassInfoByFullName("Error");
        if (!errorInfo || errorInfo->isDeclaration)
        {
            return;
        }

        theModule->setAttr(SHARED_LIB_KEYS_CONTRACT_ATTR_NAME,
                           builder.getStrArrayAttr({SHARED_LIB_KEYS_CONTRACT + std::to_string(ANY_KEYS_CONTRACT_VERSION), ""}));

        // whatever the library itself boxes
        for (auto &classInfo : moduleClasses)
        {
            if (!classInfo->isDeclaration && isErrorClass(classInfo))
            {
                ensureAnyKeysAdapter(location, classInfo->classType, genContext);
            }
        }
    }

    void MLIRGenImpl::makeAnyKeysAdapter(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        type = TypeOfOpHelper::typeOfBaseType(type);

        // The library's: compiled there already, with all it calls. No function is declared for it here - a private one
        // only a descriptor names is erased by SymbolDCE - the lowering declares the symbol (keysAdapterNameOf)
        if (takeLibraryKeysAdapter(type))
        {
            mlir::NamedAttrList taken;
            if (auto existing = theModule->getAttrOfType<mlir::DictionaryAttr>(ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME))
            {
                taken.append(existing.getValue());
            }

            taken.set(std::to_string(MLIRHelper::hashOfType(type)), builder.getStringAttr(anyKeysAdapterSymbolName(type)));
            theModule->setAttr(ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME, taken.getDictionary(builder.getContext()));
            requestMemberTablesOfTakenAdapter();
            return;
        }

        auto isArray = isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type);
        // a dictionary (`{ [k: string]: T }`, an object literal with a key known only at run time): its keys are its
        // entries', known at run time, not its class's members (TSLANG 191)
        auto isDictionary = dictionaryClassInfoOf(type, genContext) != nullptr;
        SmallVector<std::string> values;
        SmallVector<std::string> methods;
        llvm::StringSet<> optionals;
        llvm::StringSet<> readOnly;
        llvm::StringMap<mlir::Type> types;
        if (!isArray && !isDictionary && !anyKeysOfType(type, values, methods, &optionals, &readOnly, &types))
        {
            return;
        }

        // an object literal's accessor (its `get_k` / `set_k` fields): one with no getter reads as undefined, one with no
        // setter is not written - as JavaScript's. The adapter read the getter that was not there and did not compile, and
        // the program with it (`x = this` in a setter, #1926)
        llvm::StringSet<> writeOnly;
        if (isa<mlir_ts::ObjectType>(type))
        {
            for (auto &key : values)
            {
                auto hasField = [&](StringRef fieldName) {
                    return (bool)mth.getFieldTypeByFieldName(type, MLIRHelper::TupleFieldName(fieldName, builder.getContext()));
                };
                auto getter = hasField("get_" + key);
                auto setter = hasField("set_" + key);
                if (setter && !getter)
                {
                    writeOnly.insert(key);
                }
                else if (getter && !setter)
                {
                    readOnly.insert(key);
                }
            }
        }

        auto hash = MLIRHelper::hashOfType(type);
        if (anyKeysAdaptersInProgress.contains(hash))
        {
            return;
        }

        if (auto existing = theModule->getAttrOfType<mlir::DictionaryAttr>(ANY_KEYS_ADAPTERS_ATTR_NAME);
            existing && existing.get(std::to_string(hash)))
        {
            return;
        }

        anyKeysAdaptersInProgress.insert(hash);
        auto inProgress = llvm::make_scope_exit([&]() { anyKeysAdaptersInProgress.erase(hash); });

        auto has = std::to_string(ANY_KEYS_OP_HAS);
        auto set = std::to_string(ANY_KEYS_OP_SET);
        auto keysOp = std::to_string(ANY_KEYS_OP_KEYS);
        auto deleteOp = std::to_string(ANY_KEYS_OP_DELETE);
        auto closedOp = std::to_string(ANY_KEYS_OP_CLOSED);
        auto closeOp = std::to_string(ANY_KEYS_OP_CLOSE);
        // how far a value that is not a dictionary is closed (ANY_KEYS_OP_CLOSED): it can't be closed further
        // (ANY_KEYS_OP_CLOSE), and a key of it can't be deleted (ANY_KEYS_OP_DELETE)
        auto fixedKeys = [&](StringRef closed, StringRef deleteError) {
            return "if (op == " + deleteOp + ") " + throwTypeErrorSource(deleteError) + "\n"
                   "if (op == " + closedOp + ") return <any>" + closed.str() + ";\n"
                   "if (op == " + closeOp + ") return undefined;\n";
        };
        // a write of a key the type has not got: a value's keys are its type's, none is added
        auto noNewKey = "if (op == " + set + ") " +
                        throwTypeErrorSource("a key the type of the value in the value of type any has not got can't be written") + "\n";
        auto notThere = noNewKey + "return op == " + has + " ? <any>false : undefined;\n";
        auto throwWrongKind = throwTypeErrorSource("the value written through a value of type any is not of the key's type");

        std::string name;
        std::string src;
        if (isDictionary)
        {
            // closed by Object.preventExtensions, seal, freeze (its `close`); one of a library older than its `close`
            // and `closed` (or a program's own) is never closed
            auto dictionaryInfo = dictionaryClassInfoOf(type, genContext);
            auto closable = dictionaryInfo->getMethodIndex("close") >= 0 && dictionaryInfo->getMethodIndex("closed") >= 0;
            std::string closing =
                closable ? "if (op == " + closedOp + ") { let c = 0; if (Object.isFrozen(d)) c = 3; else if (Object.isSealed(d)) c = 2; "
                           "else if (!Object.isExtensible(d)) c = 1; return <any>c; }\n"
                           "if (op == " + closeOp + ") { const l = <number>value; if (l == 1) Object.preventExtensions(d); "
                           "else if (l == 2) Object.seal(d); else if (l == 3) Object.freeze(d); return undefined; }\n"
                         : "if (op == " + closedOp + ") return <any>0;\n"
                           "if (op == " + closeOp + ") " + throwTypeErrorSource("this dictionary can't be closed") + "\n";

            // its entries, by a key as text (a number key is its text, as an object's is)
            name = closable ? "__any_keys_dictionary" : "__any_keys_dictionary_open";
            src = "function " + name + "<T>(box: any, op: number, key: any, value: any): any {\n"
                  "const d = <T>box;\n"
                  "if (op == " + keysOp + ") { const r: string[] = []; for (const e in d) r.push(e); return <any>r; }\n"
                  + closing +
                  anyKeyKindSource +
                  "let k = \"\";\n"
                  "if (kt == \"string\") k = <string>key;\n"
                  "else if (isNumber) k = \"\" + <number>key;\n"
                  "else {\n" + notThere + "}\n"
                  // (what console.log asks: this object's keys are its entries, #2232)
                  "if (op == " + has + ") return <any>(k in d || k == \".dictionary\");\n"
                  "if (op == " + deleteOp + ") { delete d[k]; return <any>true; }\n"
                  "if (op == " + set + ") { d[k] = value; return undefined; }\n"
                  "return <any>d[k];\n"
                  "}\n";
        }
        else if (isArray)
        {
            // a write of an element in range, or one past the end (it grows by one). One function for each kind
            // of element a write checks (anyKeyValueKind): `_n` numbers, `_s` strings, `_b` booleans.
            auto elementType = isa<mlir_ts::ArrayType>(type) ? mlir::cast<mlir_ts::ArrayType>(type).getElementType()
                                                            : mlir::cast<mlir_ts::ConstArrayType>(type).getElementType();
            elementType = mth.stripLiteralType(elementType);
            // (an element that may be undefined is not checked: one function per name)
            auto kindCheck = isa<mlir_ts::OptionalType>(elementType) ? std::string()
                                                                     : anyKeyValueKindCheck(elementType, false, throwWrongKind);
            auto suffix = kindCheck.empty()                           ? ""
                          : isa<mlir_ts::StringType>(elementType)    ? "_s"
                          : isa<mlir_ts::BooleanType>(elementType)   ? "_b"
                                                                     : "_n";
            // a union an `any` is not cast to (`(number | string[])[]`: what array a box holds is not known): its elements are
            // read, not written (the adapter did not compile, and the module with it, #1646)
            auto elementUnion = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(elementType));
            auto readOnlyElements = elementUnion && (!canCastAnyToUnion(location, elementUnion) ||
                llvm::any_of(elementUnion.getTypes(), [](mlir::Type member) {
                    return isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(member); }));
            if (readOnlyElements)
            {
                suffix = "_r";
            }

            auto write = readOnlyElements
                ? throwTypeErrorSource("an element of this union type can't be written through a value of type any: cast the array to its type") + "\n"
                : kindCheck + "\n"
                  "if (inside) { a[i] = value; return undefined; }\n"
                  "if (i == a.length) { a.push(value); return undefined; }\n" +
                  throwTypeErrorSource("an element of an array can only be written in its range or just past its end") + "\n";
            name = "__any_keys_array" + std::string(suffix);
            src = "function " + name + "<T>(box: any, op: number, key: any, value: any): any {\n" +
                  anyKeyKindSource +
                  "const a = <T>box;\n" +
                  fixedKeys("0", "an element of an array can't be deleted through a value of type any") +
                  "if (op == " + keysOp + ") { const r: string[] = []; for (let i = 0; i < a.length; i++) r.push(\"\" + i); return <any>r; }\n"
                  // (an index as text, as Object.keys and for...in give it: `a["1"]`, #2100)
                  "let i = -1;\n"
                  "let isIndex = false;\n"
                  "if (isNumber) { i = <number>key; isIndex = true; }\n"
                  "else if (kt == \"string\") { const s = <string>key; const n = +s; if (\"\" + n == s) { i = n; isIndex = true; } }\n"
                  "if (isIndex) {\n"
                  "const inside = i >= 0 && i < a.length && i % 1 == 0;\n"
                  "if (op == " + set + ") {\n" + write +
                  "}\n"
                  "if (op == " + has + ") return <any>inside;\n"
                  "if (inside) return <any>a[i];\n"
                  "return undefined;\n"
                  "}\n"
                  "if (kt == \"string\" && <string>key == \"length\") {\n"
                  // (a smaller length drops the elements past it)
                  "if (op == " + set + ") {\n"
                  "const n = <number>value;\n"
                  "if (!(n >= 0 && n <= a.length && n % 1 == 0)) " + throwTypeErrorSource("the length of an array can't be made greater through a value of type any") + "\n"
                  "while (a.length > n) a.pop();\n"
                  "return undefined;\n"
                  "}\n"
                  "return op == " + has + " ? <any>true : <any>a.length;\n"
                  "}\n" +
                  notThere +
                  "}\n";
        }
        else
        {
            auto quote = [](StringRef text) {
                std::string quoted = "\"";
                for (auto c : text)
                {
                    if (c == '"' || c == '\\')
                    {
                        quoted += '\\';
                    }

                    quoted += c;
                }

                return quoted + "\"";
            };

            auto isIndex = [](StringRef text) {
                return !text.empty() && llvm::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
            };

            name = "__any_keys_" + std::to_string(hash);
            src = "function " + name + "<T>(box: any, op: number, key: any, value: any): any {\n"
                  "const o = <T>box;\n" +
                  fixedKeys("2", "a key of an object can't be deleted: its keys are fixed when it is made");

            // an object of a subclass has keys of its own: its class's adapter reads them (its member table,
            // CLASS_VTABLE_MEMBERS_SLOT), as JavaScript reads the object, not the type it was boxed as
            auto classType = dyn_cast<mlir_ts::ClassType>(type);
            if (classType)
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (classInfo && classInfo->getHasVirtualTable() && !classInfo->isCppVTable)
                {
                    // a null object of the class: its vtable is not there to ask
                    src += "if (o == null) { if (op == " + keysOp + ") { const e: string[] = []; return <any>e; } " +
                           throwTypeErrorSource("a key of null or undefined can't be read or written") + " }\n"
                           "const actual = __actual_class_keys(o);\n"
                           "if (actual != null) return (<(box: any, op: number, key: any, value: any) => any>actual)(box, op, key, value);\n";
                }
            }

            // an interface value: the object it holds has keys of its own, and its adapter reads them - the interface names
            // some of them only (`for (const k in x)`, #1663). One made where no adapter was (another module) is read by
            // the interface's
            if (isa<mlir_ts::InterfaceType>(type))
            {
                src += "if (o == null) { if (op == " + keysOp + ") { const e: string[] = []; return <any>e; } " +
                       throwTypeErrorSource("a key of null or undefined can't be read or written") + " }\n"
                       "const actual = __any_keys_adapter(__interface_object_box(o));\n"
                       "if (actual != null) return (<(box: any, op: number, key: any, value: any) => any>actual)(__interface_object_box(o), op, key, value);\n";
            }

            // its keys (ANY_KEYS_OP_KEYS): a class object's are its fields, base class first, as JavaScript makes
            // them (an accessor or a method is the prototype's); an object's or a tuple's are every value key
            SmallVector<std::string> enumerable;
            if (classType)
            {
                std::function<void(ClassInfo::TypePtr)> fieldsOf = [&](ClassInfo::TypePtr info) {
                    for (auto &baseClass : info->baseClasses)
                    {
                        fieldsOf(baseClass);
                    }

                    auto storageType = mlir::cast<mlir_ts::ClassStorageType>(info->classType.getStorageType());
                    for (auto &field : keyOrderFields(storageType))
                    {
                        auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
                        if (fieldName && field.accessLevel == mlir_ts::AccessLevel::Public
                            && llvm::is_contained(values, fieldName.getValue().str())
                            && !llvm::is_contained(enumerable, fieldName.getValue().str()))
                        {
                            enumerable.push_back(fieldName.getValue().str());
                        }
                    }
                };

                if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()))
                {
                    fieldsOf(classInfo);
                }
            }
            else
            {
                llvm::copy_if(values, std::back_inserter(enumerable), [](auto &key) { return !isSymbolFieldName(key); });
            }

            src += "if (op == " + keysOp + ") {\nconst r: string[] = [];\n";
            for (auto &key : enumerable)
            {
                auto read = isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type) && isIndex(key) ? "o[" + key + "]"
                                                                                                    : "o[" + quote(key) + "]";
                // an optional field is a key only while it is set
                src += optionals.contains(key) ? "if (typeof " + read + " != \"undefined\") r.push(" + quote(key) + ");\n"
                                               : "r.push(" + quote(key) + ");\n";
            }

            src += "return <any>r;\n}\n";

            // a number key is its text, as a tuple's position is
            src += anyKeyKindSource +
                   "let k = \"\";\n"
                   "if (kt == \"string\") k = <string>key;\n"
                   "else if (isNumber) k = \"\" + <number>key;\n"
                   "else {\n" + notThere + "}\n";

            // a tuple is a value: the `any` holds a copy of it, which a write would change and nothing else
            auto tuple = isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type);
            auto writeOf = [&](StringRef key, const std::string &place) -> std::string {
                if (tuple)
                {
                    return "if (op == " + set + ") " +
                           throwTypeErrorSource("a key of a tuple can't be written through a value of type any: it holds a copy") + "\n";
                }

                if (readOnly.contains(key))
                {
                    return "if (op == " + set + ") " +
                           throwTypeErrorSource("an accessor with no setter can't be written through a value of type any") + "\n";
                }

                // a value of type any is not cast to a union (`v: number | string`): such a field is read through
                // any, not written (the adapter did not compile, and the module with it)
                if (auto fieldType = types.lookup(key); fieldType && isa<mlir_ts::UnionType>(mth.stripOptionalType(fieldType)))
                {
                    return "if (op == " + set + ") " +
                           throwTypeErrorSource("a field of a union type can't be written through a value of type any: cast the value to its type") + "\n";
                }

                // nor an interface's optional function (TSLANG 20590): the adapter did not compile, so the object had no keys
                // at all, `Object.keys(o)` threw (#2892)
                if (auto fieldType = types.lookup(key); isa<mlir_ts::InterfaceType>(type) && fieldType && optionals.contains(key)
                    && mth.isAnyFunctionType(mth.stripOptionalType(fieldType)))
                {
                    return "if (op == " + set + ") " +
                           throwTypeErrorSource("an optional function of an interface can't be written through a value of type any") + "\n";
                }

                return "if (op == " + set + ") { " + anyKeyValueKindCheck(types.lookup(key), optionals.contains(key), throwWrongKind) +
                       place + " = value; return undefined; }\n";
            };

            for (auto &key : values)
            {
                // a tuple's unnamed field is read by its position
                auto read = tuple && isIndex(key) ? "o[" + key + "]" : "o[" + quote(key) + "]";
                src += "if (k == " + quote(key) + ") {\n" + writeOf(key, read);
                if (optionals.contains(key))
                {
                    // an optional field not set is not there: its `typeof` says so, not the value it reads as
                    src += "const v = " + read + "; const isSet = typeof v != \"undefined\"; "
                           "if (op == " + has + ") return <any>isSet; return isSet ? <any>v : undefined; }\n";
                    continue;
                }

                src += "return op == " + has + " ? <any>true : " + (writeOnly.contains(key) ? std::string("undefined") : "<any>" + read) + ";\n}\n";
            }

            // a tuple of unnamed fields is an array in JavaScript: it has a length (#2240)
            if (tuple && !values.empty() && llvm::all_of(values, isIndex))
            {
                src += "if (k == \"length\") {\n" + writeOf("length", "") + "return op == " + has + " ? <any>true : <any>" +
                       std::to_string(values.size()) + ";\n}\n";
            }

            for (auto &key : methods)
            {
                // read, a method is bound to the object, as `o.m` is
                src += "if (k == " + quote(key) + ") { if (op == " + has + ") return <any>true; if (op == " + set + ") " +
                       throwTypeErrorSource("a method can't be written through a value of type any") +
                       " return <any>o[" + quote(key) + "]; }\n";
            }

            // ...and the class's members named at run time, its `.dyn` table (lowerRunTimeNamedMembers): read by the
            // class's name, which a class of the module's top level has (TSLANG 191)
            if (classType)
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (classInfo && classInfo->fullName == classInfo->name &&
                    classInfo->getStaticFieldIndex(MLIRHelper::TupleFieldName(".dyn", builder.getContext())) >= 0)
                {
                    src += "{ const dt = " + classInfo->name.str() + "[\".dyn\"]; if (k in dt) { if (op == " + has +
                           ") return <any>true; if (op == " + set + ") { dt[k] = value; return undefined; } return <any>dt[k]; } }\n";
                }
            }

            // `[index: number]: T` of the class: a typed array's elements, what a match of a pattern holds (#2794). A class
            // with a `length` has the keys below it
            if (classType)
            {
                std::function<const IndexInfo *(ClassInfo::TypePtr)> indexOf = [&](ClassInfo::TypePtr info) -> const IndexInfo * {
                    if (!info || !info->indexes.empty())
                    {
                        return info ? &info->indexes.front() : nullptr;
                    }

                    for (auto &baseClass : info->baseClasses)
                    {
                        if (auto *found = indexOf(baseClass))
                        {
                            return found;
                        }
                    }

                    return nullptr;
                };

                auto *indexInfo = indexOf(getClassInfoByFullName(classType.getName().getValue()));
                if (indexInfo && indexInfo->get && indexInfo->getAccessLevel == mlir_ts::AccessLevel::Public
                    && indexInfo->indexSignature && indexInfo->indexSignature.getNumInputs() > 0
                    && indexInfo->indexSignature.getNumResults() > 0
                    && mth.isNumericType(mth.stripLiteralType(indexInfo->indexSignature.getInput(0))))
                {
                    auto elementType = indexInfo->indexSignature.getResult(0);
                    auto writable = indexInfo->set && indexInfo->setAccessLevel == mlir_ts::AccessLevel::Public
                        && !isa<mlir_ts::UnionType>(mth.stripOptionalType(elementType));
                    auto write = writable ? "if (op == " + set + ") { " +
                                                anyKeyValueKindCheck(mth.stripLiteralType(elementType), isa<mlir_ts::OptionalType>(elementType), throwWrongKind) +
                                                "o[i] = value; return undefined; }\n"
                                          : noNewKey;
                    src += "{ let i = -1; let isIndex = false;\n"
                           "if (isNumber) { i = <number>key; isIndex = i >= 0 && i % 1 == 0; }\n"
                           "else { const n = +k; if (\"\" + n == k) { i = n; isIndex = n >= 0 && n % 1 == 0; } }\n"
                           "if (isIndex) {\n" + write +
                           (llvm::is_contained(values, "length")
                                ? "const inside = i < o.length;\nif (op == " + has + ") return <any>inside;\nreturn inside ? <any>o[i] : undefined;\n"
                                : "const e = <any>o[i];\nreturn op == " + has + " ? <any>(typeof e != \"undefined\") : e;\n") +
                           "} }\n";
                }
            }

            src += notThere + "}\n";
        }

        // nothing said while it is made reaches the program: what fails only leaves the type without one
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &) {});
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        GenContext adapterGenContext(genContext);
        adapterGenContext.postponedMessages = &postponedMessages;
        mlir::OpBuilder::InsertionGuard insertionGuard(builder);
        // made in full even while an imported file is only being declared (its library's code boxed the type),
        // as a specialization is: as a declaration it was made public, "'ts.Func' op symbol declaration cannot
        // have public visibility", which failed every module importing another that made one
        MLIRValueGuard<bool> declarationModeGuard(declarationMode);
        declarationMode = false;

        // a helper is named with a "." (helperSourceName), a name no program can write
        auto funcName = "." + name.substr(2);
        auto funcRef = resolveIdentifier(location, funcName, adapterGenContext);
        if (!funcRef)
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return;
            }

            funcRef = resolveIdentifier(location, funcName, adapterGenContext);
            if (!funcRef)
            {
                return;
            }
        }

        // (one the program only names - a match's `groups`, made by the library - has no members here yet: its keys were not
        // known, and Object.isSealed(m.groups) was true, #2794)
        if (isDictionary)
        {
            type = instantiatedDictionaryType(location, type, adapterGenContext);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<TypeNode> typeArguments;
        adapterGenContext.typeAliasMap.insert_or_assign(".ANY_KEYS_T", type);
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".ANY_KEYS_T")).as<Node>()));

        SmallVector<mlir::Value, 4> noOperands;
        auto instance = mlirGenSpecialized(location, funcRef, typeArguments, noOperands, adapterGenContext);
        if (instance.failed_or_no_value())
        {
            return;
        }

        auto symbolRefOp = V(instance).getDefiningOp<mlir_ts::SymbolRefOp>();
        if (!symbolRefOp || !postponedMessages.empty())
        {
            return;
        }

        // nothing calls it by name - the descriptor takes its address in TypeDescriptorOpLowering - so it is
        // public: private, SymbolDCE erased it before then (the JIT's pipeline)
        auto adapterName = symbolRefOp.getIdentifierAttr().getValue();
        // (the name by which a program looks for it in the default library)
        assert((!isa<mlir_ts::ClassType>(type) || isDictionary || adapterName == anyKeysAdapterSymbolName(type)) &&
               "a class's keys adapter is not named as anyKeysAdapterSymbolName says");
        if (auto adapterOp = theModule.lookupSymbol(adapterName))
        {
            mlir::SymbolTable::setSymbolVisibility(adapterOp, mlir::SymbolTable::Visibility::Public);
            // its call in `__any_key` returns what it returns (OwnedReturnConsumptionPass), as a call adapter's
            adapterOp->setAttr(ANY_CALL_ADAPTER_ATTR_NAME, builder.getUnitAttr());
        }

        // for the type's descriptor (TypeDescriptorOpLowering): TYPE_DESCR_KEYS
        mlir::NamedAttrList adapters;
        if (auto existing = theModule->getAttrOfType<mlir::DictionaryAttr>(ANY_KEYS_ADAPTERS_ATTR_NAME))
        {
            adapters.append(existing.getValue());
        }

        adapters.set(std::to_string(hash), builder.getStringAttr(adapterName));
        theModule->setAttr(ANY_KEYS_ADAPTERS_ATTR_NAME, adapters.getDictionary(builder.getContext()));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenAnyKey(mlir::Location location, mlir::Value box, mlir::Value key, int op,
                                                    const GenContext &genContext, mlir::Value value)
    {
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            if (anySharedElementsRefused)
            {
                return mlir::failure();
            }

            emitError(location) << TSLANG_CODE(20382) << (op == ANY_KEYS_OP_HAS      ? "'k in x' of a value of type 'any' or 'object'"
                                    : op == ANY_KEYS_OP_KEYS   ? "'for...in' or Object.keys of a value of type 'any'"
                                    : op == ANY_KEYS_OP_DELETE ? "'delete x[k]' of a value of type 'any'"
                                    : op == ANY_KEYS_OP_CLOSED || op == ANY_KEYS_OP_CLOSE
                                        ? "Object.isExtensible, isSealed, isFrozen, preventExtensions, seal or freeze of a value of type 'any'"
                                        : "element access of a value of type 'any' ('x[k]')")
                                << " is not supported under -mm=own: cast it to its type first";
            return mlir::failure();
        }

        // a key is a number or a string to the adapters: an integer or a literal is made one before it is boxed
        auto keyType = mth.stripLiteralType(mth.getBaseType(key.getType()));
        if (mth.isNumericType(keyType) && !isa<mlir_ts::NumberType>(keyType))
        {
            CAST(key, location, getNumberType(), key, genContext);
        }
        else if (isa<mlir_ts::StringType>(keyType) && key.getType() != keyType)
        {
            CAST(key, location, getStringType(), key, genContext);
        }
        // `p[sym]` of `const sym = Symbol("k")`: the key is the name a `[sym]` field is laid out by, not the symbol's
        // text (`Symbol(k)`), which read `undefined`
        else if (isa<mlir_ts::SymbolType>(keyType))
        {
            if (auto constantOp = key.getDefiningOp<mlir_ts::ConstantOp>())
            {
                if (auto name = dyn_cast<mlir::StringAttr>(constantOp.getValue()))
                {
                    key = V(mlirGenStringValue(location, name.getValue(), true));
                }
            }
        }

        CAST_A(keyValue, location, getAnyType(), key, genContext);

        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = ".any_key";
        auto funcRef = resolveIdentifier(location, funcName, genContext);
        if (!funcRef)
        {
            auto has = std::to_string(ANY_KEYS_OP_HAS);
            auto set = std::to_string(ANY_KEYS_OP_SET);
            auto keysOp = std::to_string(ANY_KEYS_OP_KEYS);
            auto deleteOp = std::to_string(ANY_KEYS_OP_DELETE);
            auto closedOp = std::to_string(ANY_KEYS_OP_CLOSED);
            auto closeOp = std::to_string(ANY_KEYS_OP_CLOSE);
            // the keys of what has none (`for (k in null)` runs no times, as in JavaScript); and it is frozen, as
            // JavaScript says of what is no object
            auto noKeys = "if (op == " + keysOp + ") { const e: string[] = []; return <T><any>e; }\n"
                          "if (op == " + closedOp + ") return <T><any>3;\n"
                          "if (op == " + closeOp + ") return <T>undefined;\n";
            // `b`: `box` before `typeof` narrowed it
            std::string src =
                "function __any_key<T>(box: any, op: number, key: any, value: any): T {\n" +
                anyKeyKindSource +
                "const b = box;\n"
                "const t = typeof b;\n"
                "if (t == \"null\" || t == \"undefined\") {\n" + noKeys +
                throwTypeErrorSource("a key of null or undefined can't be read or written") + "\n}\n"
                "if (t == \"string\") {\n"
                "if (op == " + keysOp + ") { const r: string[] = []; const cs = <string>b; "
                "for (let i = 0; i < cs.length; i++) r.push(\"\" + i); return <T><any>r; }\n"
                "if (op == " + has + ") " + throwTypeErrorSource("'k in x' of a string is not allowed") + "\n"
                "if (op == " + closedOp + ") return <T><any>3;\n"
                "if (op == " + closeOp + ") return <T>undefined;\n"
                "if (op == " + set + " || op == " + deleteOp + ") " + throwTypeErrorSource("a string can't be changed") + "\n"
                "const s = <string>b;\n"
                "if (isNumber) {\n"
                "const i = <number>key;\n"
                "if (i >= 0 && i < s.length && i % 1 == 0) return <T><any><string>s[i];\n"
                "return <T>undefined;\n"
                "}\n"
                "if (kt == \"string\" && <string>key == \"length\") return <T><any>s.length;\n"
                "return <T>undefined;\n"
                "}\n"
                "const keys = __any_keys_adapter(b);\n"
                "if (keys == null) {\n"
                "if (t == \"class\" || t == \"tuple\" || t == \"interface\" || t == \"array\" || t == \"object\") " +
                throwTypeErrorSource("the keys of the value in the value of type any are not known: it was boxed where they were not") + "\n" +
                noKeys +
                "if (op == " + has + ") " + throwTypeErrorSource("'k in x' of a value that is not an object is not allowed") + "\n"
                "if (op == " + set + " || op == " + deleteOp + ") " +
                throwTypeErrorSource("a key of a value that is not an object can't be written") + "\n"
                "return <T>undefined;\n"
                "}\n"
                "return <T>(<(box: any, op: number, key: any, value: any) => any>keys)(b, op, key, value);\n"
                "}\n";

            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return mlir::failure();
            }

            funcRef = resolveIdentifier(location, funcName, genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        GenContext keyGenContext(genContext);
        keyGenContext.typeAliasMap.insert_or_assign(".ANY_KEY_T", getAnyType());

        mlir::Value valueValue;
        if (value)
        {
            CAST(valueValue, location, getAnyType(), value, genContext);
        }
        else
        {
            CAST(valueValue, location, getAnyType(),
                 builder.create<mlir_ts::UndefOp>(location, getUndefinedType()), genContext);
        }

        SmallVector<mlir::Value, 4> operands;
        operands.push_back(box);
        operands.push_back(builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(op)));
        operands.push_back(keyValue);
        operands.push_back(valueValue);

        auto result = mlirGenCallExpression(location, funcRef,
                                            {nf.createTypeReferenceNode(nf.createIdentifier(S(".ANY_KEY_T")).as<Node>())},
                                            operands, keyGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)

        // the one call through a value in `__any_key` is the adapter's: it returns what the adapter returns, a box
        // its caller owns (OwnedReturnConsumptionPass)
        markAnyAdapterCalls("___any_key<");

        if (op == ANY_KEYS_OP_HAS || op == ANY_KEYS_OP_DELETE)
        {
            return cast(location, getBooleanType(), V(result), genContext);
        }

        if (op == ANY_KEYS_OP_CLOSED)
        {
            return cast(location, getNumberType(), V(result), genContext);
        }

        if (op == ANY_KEYS_OP_CLOSE)
        {
            return box;
        }

        if (op == ANY_KEYS_OP_SET)
        {
            // `x[k] = v` is `v`
            return value;
        }

        if (op == ANY_KEYS_OP_KEYS)
        {
            // a new array each time: the keys, as `for...in` and Object.keys give them
            return cast(location, mlir_ts::ArrayType::get(getStringType()), V(result), genContext);
        }

        if (auto definingOp = V(result).getDefiningOp())
        {
            definingOp->setAttr(ANY_KEY_READ_ATTR_NAME, builder.getUnitAttr());
        }

        anyKeyReads[V(result)] = {box, keyValue};
        return result;
    }

} // namespace mlirgen
} // namespace typescript
