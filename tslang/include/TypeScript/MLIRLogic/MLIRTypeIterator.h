#ifndef MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEITERATOR_H_
#define MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEITERATOR_H_

#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include <functional>

#define DEBUG_TYPE "mlir"

namespace mlir_ts = mlir::typescript;

namespace typescript
{

class MLIRTypeIterator
{
  public:
    std::function<bool(mlir::Type)> f;
    mlir::SetVector<mlir::Type> stack;
    mlir::SmallPtrSet<mlir::Type, 32> usedTypes;
    // a type walked already is skipped and the walk goes on (forEachAll); by default it ends the walk
    bool continueAfterUsed = false;

    MLIRTypeIterator(std::function<bool(mlir::Type)> f_) : f(f_), usedTypes()
    {
    }

    MLIRTypeIterator(std::function<bool(mlir::Type)> f_,
        std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName,
        std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName,
        std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName,
        std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName) 
        : f(f_), usedTypes(),
          getClassInfoByFullName(getClassInfoByFullName),
          getGenericClassInfoByFullName(getGenericClassInfoByFullName),
          getInterfaceInfoByFullName(getInterfaceInfoByFullName),
          getGenericInterfaceInfoByFullName(getGenericInterfaceInfoByFullName)
    {
    }

    // TODO: add logic to resolve class type, interafce type, etc
    bool iterate(mlir::Type def)
    {
        if (!f(def))
            return false;

        if (!def)
        {
            return false;
        }

        if (!usedTypes.contains(def))
        {
            usedTypes.insert(def);
        }
        else
        {
            return continueAfterUsed;
        }

        auto result = llvm::TypeSwitch<mlir::Type, bool>(def)
                          .Case<mlir_ts::ArrayType>([&](auto t) {
                              // (a recursive alias holds itself: walked once)
                              if (isa<mlir_ts::RecursiveAliasType>(t.getStoredElement()) && usedTypes.contains(t.getElementType()))
                                  return true;
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::BoundFunctionType>([&](auto t) {
                              for (auto subType : t.getInputs())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              for (auto subType : t.getResults())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::BoundRefType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::ClassType>([&](auto t) {
                            // (a type helper made without the program's classes, `typeof` lowering's: the class itself)
                            if (auto srcClassInfo = getClassInfoByFullName ? getClassInfoByFullName(t.getName().getValue()) : ClassInfo::TypePtr()) {
                                for (auto &pair : srcClassInfo->typeParamsWithArgs)
                                {
                                    if (!iterate(std::get<1>(pair.getValue())))
                                        return false;    
                                }

                                for (auto &baseClass : srcClassInfo->baseClasses)
                                {
                                    if (!iterate(baseClass->classType))
                                        return false;    
                                }

                                for (auto &impl : srcClassInfo->implements)
                                {
                                    if (!iterate(impl.interface->interfaceType))
                                        return false;    
                                }

                                if (!iterate(srcClassInfo->classType.getStorageType()))
                                    return false;                                
                            }
                              
                            return true;
                          })
                          .Case<mlir_ts::ClassStorageType>([&](auto t) {
                            for (auto &fieldInfo : t.getFields()) {
                                if (!iterate(fieldInfo.type))
                                    return false;                                
                            }       
                                
                            return true;
                          })
                          .Case<mlir_ts::InterfaceType>([&](auto t) {
                            if (auto srcInterfaceInfo = getInterfaceInfoByFullName ? getInterfaceInfoByFullName(t.getName().getValue()) : InterfaceInfo::TypePtr()) {
                                for (auto &pair : srcInterfaceInfo->typeParamsWithArgs)
                                {
                                    if (!iterate(std::get<1>(pair.getValue())))
                                        return false;    
                                }

                                for (auto &impl : srcInterfaceInfo->extends)
                                {
                                    if (!iterate(std::get<1>(impl)->interfaceType))
                                        return false;    
                                }                                
                            }
                            
                            return true;
                          })
                          .Case<mlir_ts::ConstArrayType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::ConstArrayValueType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::ConstTupleType>([&](auto t) {
                              for (auto subType : t.getFields())
                              {
                                 if (!iterate(subType.type))
                                    return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::EnumType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;

                              return true;
                          })
                          .Case<mlir_ts::FunctionType>([&](auto t) {
                              for (auto subType : t.getInputs())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              for (auto subType : t.getResults())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::HybridFunctionType>([&](auto t) {
                              for (auto subType : t.getInputs())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              for (auto subType : t.getResults())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::ConstructFunctionType>([&](auto t) {
                              for (auto subType : t.getInputs())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              for (auto subType : t.getResults())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::ExtensionFunctionType>([&](auto t) {
                              for (auto subType : t.getInputs())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              for (auto subType : t.getResults())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })                          
                          .Case<mlir_ts::InferType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::LiteralType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::OptionalType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::RefType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::SharedType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::WeakRefType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::NpuArrayType>([&](auto) { return true; })
                          .Case<mlir_ts::GpuArrayType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::TupleType>([&](auto t) {
                              for (auto subType : t.getFields())
                              {
                                  if (!iterate(subType.type))
                                      return false;
                              }

                              return true;
                          })
                          // a @value value is its storage tuple
                          .Case<mlir_ts::ValueType>([&](auto t) {
                              if (!iterate(t.getStorageType()))
                                  return false;
                              return true;
                          })
                          .Case<mlir_ts::UnionType>([&](auto t) {
                              for (auto subType : t.getTypes())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::IntersectionType>([&](auto t) {
                              for (auto subType : t.getTypes())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })
                          .Case<mlir_ts::ValueRefType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;

                              return true;
                          })
                          .Case<mlir_ts::ConditionalType>([&](auto t) {
                              if (!iterate(t.getCheckType()))
                                  return false;
                              if (!iterate(t.getExtendsType()))
                                  return false;
                              if (!iterate(t.getTrueType()))
                                  return false;
                              if (!iterate(t.getFalseType()))
                                  return false;

                              return true;
                          })
                          .Case<mlir_ts::IndexAccessType>([&](auto t) {
                              // the key first: a walk ends at a type it met before, and the object's types repeat
                              // (`{ a: { x: number }; b: { x: number } }[K]` was no generic type, #1758)
                              if (!iterate(t.getIndexType()))
                                  return false;
                              if (!iterate(t.getType()))
                                  return false;

                              return true;
                          })                          
                          .Case<mlir_ts::KeyOfType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;

                              return true;
                          })                          
                          .Case<mlir_ts::MappedType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;
                              if (!iterate(t.getNameType()))
                                  return false;
                              if (!iterate(t.getConstrainType()))
                                  return false;

                              return true;
                          })                          
                          .Case<mlir_ts::TypeReferenceType>([&](auto t) {
                              for (auto subType : t.getTypes())
                              {
                                  if (!iterate(subType))
                                      return false;
                              }

                              return true;
                          })               
                          .Case<mlir_ts::TypePredicateType>([&](auto t) {
                              if (!iterate(t.getElementType()))
                                  return false;

                              return true;
                          })       
                          .Case<mlir_ts::NamedGenericType>([&](auto t) {
                              return true;
                          })                                                             
                          .Case<mlir_ts::ObjectType>([&](auto t) {
                              if (!iterate(t.getStorageType()))
                                  return false;

                              return true;
                          })                          
                          .Case<mlir_ts::ObjectStorageType>([&](auto t) {
                            for (auto &fieldInfo : t.getFields()) {
                                if (!iterate(fieldInfo.type))
                                    return false;                                
                            }       
                                
                            return true;
                          })                          
                          .Case<mlir_ts::NeverType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::UnknownType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::AnyType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::NumberType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::StringType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::BooleanType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::UndefinedType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::VoidType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::ByteType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::CharType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::OpaqueType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::ConstType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::SymbolType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir_ts::NullType>([&](auto) {
                              return true;
                          })
                          .Case<mlir_ts::BigIntType>([&](auto) {
                              return true;
                          })
                          .Case<mlir_ts::NamespaceType>([&](auto) {
                              // a leaf type (just a name, no nested mlir::Type to recurse into) -
                              // was missing from this switch entirely (confirmed via grep against
                              // TypeScriptTypes.td's full type list), crashing whenever a
                              // namespace-qualified generic reference (e.g. `NS.Box<T>`) reached
                              // isGenericType/hasInferType/etc.
                              return true;
                          })
                          .Case<mlir::NoneType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir::IntegerType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir::FloatType>([&](auto) {
                              return true;
                          })                          
                          .Case<mlir::IndexType>([&](auto) {
                              return true;
                          })     
                          .Default([](mlir::Type t) {
                            // this switch is meant to be exhaustive over every mlir_ts type (see
                            // the NamespaceType case just added above, confirmed missing via a
                            // grep against TypeScriptTypes.td's full type list) - fail cleanly
                            // rather than crash if some other type still isn't covered.
                            LLVM_DEBUG(llvm::dbgs() << "\n!! Type Iteration is not implemented for : " << t << "\n";);
                            return true;
                          });

        return result;
    }

protected:
    std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName;

    std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName;

    std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName;

    std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName;    
};

class MLIRTypeIteratorLogic
{
  public:
    MLIRTypeIteratorLogic() = default;

    MLIRTypeIteratorLogic(
        std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName,
        std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName,
        std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName,
        std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName) 
        : getClassInfoByFullName(getClassInfoByFullName),
          getGenericClassInfoByFullName(getGenericClassInfoByFullName),
          getInterfaceInfoByFullName(getInterfaceInfoByFullName),
          getGenericInterfaceInfoByFullName(getGenericInterfaceInfoByFullName)
    {
    }

    void forEach(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        MLIRTypeIterator iter(f, getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName);
        iter.iterate(type);
    }

    // every type in it, each once: a type met again does not end the walk, as it does forEach's
    void forEachAll(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        MLIRTypeIterator iter(f, getClassInfoByFullName, getGenericClassInfoByFullName,
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName);
        iter.continueAfterUsed = true;
        iter.iterate(type);
    }

    bool some(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        auto result = false;
        forEach(type, [&](mlir::Type type) {
            result |= f(type);
            return !result;
        });

        return result;
    }

    bool every(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        auto result = true;
        forEach(type, [&](mlir::Type type) {
            result &= f(type);
            return result;
        });

        return result;
    }

protected:
    std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName;

    std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName;

    std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName;

    std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName;        
};

} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEITERATOR_H_
