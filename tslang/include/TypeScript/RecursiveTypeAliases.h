#ifndef TYPESCRIPT_RECURSIVETYPEALIASES_H_
#define TYPESCRIPT_RECURSIVETYPEALIASES_H_

#include "TypeScript/MLIRLogic/MLIRHelper.h"
#include "TypeScript/VisitorAST.h"

#include "node_factory.h"
#include "parser_types.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <functional>
#include <string>
#include <vector>

namespace typescript
{

// A type alias that names itself through an object type (#1556):
//
//   type Tree = { name: string, kids: Tree[] };
//   type Expr = { t: "num", v: number } | { t: "add", l: Expr, r: Expr };
//
// A type literal is a tuple, which holds its fields in place and can't name itself; an interface can. So the object types
// on the way round are made interfaces, right after the file is parsed:
//
//   interface Tree { name: string, kids: Tree[] }
//   interface Expr$2 { t: "add", l: Expr, r: Expr }   type Expr = { t: "num", v: number } | Expr$2;
//
// Aliases that name each other are found too. One with no object type on the way is left as
// it is, for expandTypeAlias: `type J = string | J[]` holds itself by its name in the array, any other is an error.
class RecursiveTypeAliases
{
    using Statements = NodeArray<PTR(ts::Statement)>;

    ts::NodeFactory nf{ts::NodeFactoryFlags::None};

    // the aliases of one list of statements, and the ones each names
    llvm::StringMap<ts::TypeAliasDeclaration> aliases;
    llvm::StringMap<llvm::StringSet<>> named;

    template <typename F> static void eachNamedType(ts::Node node, F functor)
    {
        FilterVisitorAST<ts::TypeReferenceNode> visitor(SyntaxKind::TypeReference, [&](auto reference) {
            if (reference->typeName == SyntaxKind::Identifier)
            {
                functor(MLIRHelper::getName(reference->typeName.template as<ts::Identifier>()));
            }
        });
        visitor.visit(node);
    }

    // whether the alias `from` is `to`, or names it, itself or through others
    bool leadsTo(llvm::StringRef from, llvm::StringRef to, llvm::StringSet<> &seen)
    {
        if (from == to)
        {
            return true;
        }

        if (!seen.insert(from).second)
        {
            return false;
        }

        auto found = named.find(from);
        return found != named.end() && llvm::any_of(found->getValue(), [&](auto &next) { return leadsTo(next.getKey(), to, seen); });
    }

    bool nodeLeadsTo(ts::Node node, llvm::StringRef to)
    {
        auto leads = false;
        eachNamedType(node, [&](std::string name) {
            llvm::StringSet<> seen;
            leads = leads || (aliases.count(name) && leadsTo(name, to, seen));
        });
        return leads;
    }

    // `{ [k: string]: J }`: a dictionary, a class of the library that can be named before J is known
    // (MLIRGenImpl::recursiveAliasDictionary)
    static bool isDictionaryOfName(ts::TypeNode type)
    {
        if (type != SyntaxKind::TypeLiteral)
        {
            return false;
        }

        auto literal = type.as<ts::TypeLiteralNode>();
        if (literal->members.size() != 1 || literal->members.front() != SyntaxKind::IndexSignature)
        {
            return false;
        }

        auto signature = ts::Node(literal->members.front()).as<ts::IndexSignatureDeclaration>();
        return signature->type && signature->type == SyntaxKind::TypeReference;
    }

    template <typename T, typename U> static void placeAs(T &made, U &source)
    {
        made->pos = source->pos;
        made->_end = source->_end;
        made->parent = source->parent;
    }

    ts::InterfaceDeclaration interfaceOf(ts::TypeAliasDeclaration alias, llvm::StringRef name, ts::TypeLiteralNode literal)
    {
        auto nameNode = nf.createIdentifier(convertUTF8toWide(name.str()));
        placeAs(nameNode, alias->name);
        auto made = nf.createInterfaceDeclaration(alias->modifiers, nameNode, alias->typeParameters, undefined, literal->members);
        placeAs(made, alias);
        return made;
    }

    // the object types in `type` that lead back to the alias, each made an interface of its own
    ts::TypeNode lift(ts::TypeNode type, ts::TypeAliasDeclaration alias, llvm::StringRef name, int &count,
                      std::vector<ts::InterfaceDeclaration> &made)
    {
        auto kind = (SyntaxKind)type;
        if (kind == SyntaxKind::UnionType)
        {
            for (auto &member : type.as<ts::UnionTypeNode>()->types)
            {
                member = lift(member, alias, name, count, made);
            }
        }
        else if (kind == SyntaxKind::ArrayType)
        {
            auto arrayType = type.as<ts::ArrayTypeNode>();
            arrayType->elementType = lift(arrayType->elementType, alias, name, count, made);
        }
        else if (kind == SyntaxKind::ParenthesizedType)
        {
            auto inner = type.as<ts::ParenthesizedTypeNode>();
            inner->type = lift(inner->type, alias, name, count, made);
        }
        else if (kind == SyntaxKind::TypeLiteral && !isDictionaryOfName(type))
        {
            count++;
            if (nodeLeadsTo(type, name))
            {
                auto interfaceName = name.str() + "$" + std::to_string(count);
                made.push_back(interfaceOf(alias, interfaceName, type.as<ts::TypeLiteralNode>()));

                NodeArray<ts::TypeNode> arguments;
                for (auto parameter : alias->typeParameters)
                {
                    auto argument = nf.createTypeReferenceNode(parameter->name.as<ts::Identifier>());
                    placeAs(argument, type);
                    arguments.push_back(argument);
                }

                auto nameNode = nf.createIdentifier(convertUTF8toWide(interfaceName));
                placeAs(nameNode, type);
                auto reference = arguments.empty() ? nf.createTypeReferenceNode(nameNode)
                                                   : nf.createTypeReferenceNode(nameNode, arguments);
                placeAs(reference, type);
                return reference;
            }
        }

        return type;
    }

    // `isBlock`: the statements run in order, so an interface of a block can't name an alias declared after it. An alias
    // is only a name until it is used: those of a block are moved before its interfaces
    template <typename List> void rewriteStatements(List &statements, bool isBlock)
    {
        aliases.clear();
        named.clear();
        auto hasInterface = false;
        for (auto &statement : statements)
        {
            hasInterface |= statement == SyntaxKind::InterfaceDeclaration;
            if (statement == SyntaxKind::TypeAliasDeclaration)
            {
                auto alias = ts::Node(statement).as<ts::TypeAliasDeclaration>();
                aliases[MLIRHelper::getName(alias->name)] = alias;
            }
        }

        if (aliases.empty())
        {
            return;
        }

        for (auto &pair : aliases)
        {
            auto &names = named[pair.getKey()];
            eachNamedType(pair.getValue()->type, [&](std::string name) { names.insert(name); });
        }

        std::vector<ts::Statement> made;
        auto changed = false;
        for (auto &statement : statements)
        {
            if (statement != SyntaxKind::TypeAliasDeclaration)
            {
                made.push_back(statement);
                continue;
            }

            auto alias = ts::Node(statement).as<ts::TypeAliasDeclaration>();
            auto name = MLIRHelper::getName(alias->name);
            if (!nodeLeadsTo(alias->type, name))
            {
                made.push_back(statement);
                continue;
            }

            if (alias->type == SyntaxKind::TypeLiteral && !isDictionaryOfName(alias->type))
            {
                made.push_back(interfaceOf(alias, name, alias->type.template as<ts::TypeLiteralNode>()));
                changed = hasInterface = true;
                continue;
            }

            auto count = 0;
            std::vector<ts::InterfaceDeclaration> interfaces;
            alias->type = lift(alias->type, alias, name, count, interfaces);
            made.push_back(statement);
            for (auto &declaration : interfaces)
            {
                made.push_back(declaration);
                changed = hasInterface = true;
            }
        }

        if (isBlock && hasInterface)
        {
            std::stable_partition(made.begin(), made.end(), [](ts::Statement &statement) {
                return statement == SyntaxKind::TypeAliasDeclaration;
            });
            changed = true;
        }

        if (changed)
        {
            auto pos = statements.pos;
            auto end = statements._end;
            statements.clear();
            for (auto &statement : made)
            {
                statements.push_back(statement);
            }

            statements.pos = pos;
            statements._end = end;
        }
    }

  public:
    void rewrite(ts::SourceFile sourceFile)
    {
        std::vector<ts::Block> blocks;
        std::vector<ts::ModuleBlock> moduleBlocks;
        FilterVisitorAST<ts::Block> blockVisitor(SyntaxKind::Block, [&](auto block) { blocks.push_back(block); });
        blockVisitor.visit(sourceFile);
        FilterVisitorAST<ts::ModuleBlock> moduleBlockVisitor(SyntaxKind::ModuleBlock, [&](auto block) { moduleBlocks.push_back(block); });
        moduleBlockVisitor.visit(sourceFile);

        rewriteStatements(sourceFile->statements, false);
        for (auto &block : moduleBlocks)
        {
            rewriteStatements(block->statements, false);
        }

        for (auto &block : blocks)
        {
            rewriteStatements(block->statements, true);
        }
    }
};

} // namespace typescript

#endif // TYPESCRIPT_RECURSIVETYPEALIASES_H_
