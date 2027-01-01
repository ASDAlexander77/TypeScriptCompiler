#ifndef VISITOR_AST_H
#define VISITOR_AST_H

#include "parser.h"
#include "utilities.h"

#include <functional>
#include <vector>

namespace ts
{
// Visits `from` and every node under it, each before its own children and children first to last, as a recursion
// would - but from a work list: a recursion took one level per level of a long `a + b + c ...` and overflowed the stack
// at about 556 terms (GitHub #1439). `each` returns false to skip what is under the node.
// `each` is given every node under `from` with the node it is in (the parser sets few parents)
inline void visitWithParent(Node from, const std::function<void(Node, Node)> &each)
{
    // (a work list, as visitPreorder's)
    std::vector<Node> work{from};
    Node node;
    FuncT<> collect = [&](Node child) -> Node {
        if (child)
        {
            each(child, node);
            work.push_back(child);
        }

        return undefined;
    };

    while (!work.empty())
    {
        node = work.back();
        work.pop_back();
        forEachChild(node, collect);
    }
}

inline void visitPreorder(Node from, const std::function<bool(Node)> &each)
{
    std::vector<Node> work;
    std::vector<Node> children;
    FuncT<> collect = [&](Node child) -> Node {
        if (child)
        {
            children.push_back(child);
        }

        return undefined;
    };

    if (from)
    {
        work.push_back(from);
    }

    while (!work.empty())
    {
        auto node = work.back();
        work.pop_back();
        if (!each(node))
        {
            continue;
        }

        children.clear();
        forEachChild(node, collect);
        work.insert(work.end(), children.rbegin(), children.rend());
    }
}

class VisitorASTBase
{
  protected:
    virtual ~VisitorASTBase(){};
    virtual void visitTree(Node tree) = 0;
    virtual bool isFiltered(Node tree)
    {
        return false;
    };

  public:
    void visit(Node node)
    {
        // No callback for arrays: forEachChild then walks a node's arrays where they are, where one
        // made a NodeArray<Node> copy of every array it passed - the copies were the most of a walk
        // (a work list, not a recursion: one level of it per level of a long `a + b + c ...` in a function's body
        // overflowed the stack at about 556 terms, GitHub #1439. Each node's children are pushed in reverse, so
        // they are still visited first to last, each before its own children, as the recursion did)
        std::vector<ts::Node> work;
        std::vector<ts::Node> children;
        ts::FuncT<> collect = [&](ts::Node child) -> ts::Node {
            if (child)
            {
                children.push_back(child);
            }

            return undefined;
        };

        auto pushChildren = [&](ts::Node parent) {
            children.clear();
            ts::forEachChild(parent, collect);
            work.insert(work.end(), children.rbegin(), children.rend());
        };

        pushChildren(node);
        while (!work.empty())
        {
            auto child = work.back();
            work.pop_back();
            if (isFiltered(child))
            {
                continue;
            }

            visitTree(child);
            pushChildren(child);
        }
    }
};

class VisitorAST : public VisitorASTBase
{
  protected:
    std::function<void(Node)> functor;

  public:
    VisitorAST(std::function<void(Node)> functor) : functor(functor)
    {
    }

  protected:
    virtual void visitTree(Node node) override
    {
        functor(node);
    }
};

template <typename T> class FilterVisitorAST : public VisitorASTBase
{
  protected:
    SyntaxKind kind;
    std::function<void(T)> functor;

  public:
    FilterVisitorAST(SyntaxKind kind, std::function<void(T)> functor) : kind(kind), functor(functor)
    {
    }

  protected:
    virtual void visitTree(Node node) override
    {
        if (kind == node)
        {
            functor(node.as<T>());
        }
    }
};

template <typename T> class FilterVisitorSkipFuncsAST : public FilterVisitorAST<T>
{
  public:
    FilterVisitorSkipFuncsAST(SyntaxKind kind, std::function<void(T)> functor) : FilterVisitorAST<T>(kind, functor)
    {
    }

  protected:
    virtual bool isFiltered(Node node) override
    {
        SyntaxKind currentkind = node;
        switch (currentkind)
        {
        case SyntaxKind::MethodDeclaration:
        case SyntaxKind::Constructor:
        case SyntaxKind::GetAccessor:
        case SyntaxKind::SetAccessor:
        case SyntaxKind::FunctionExpression:
        case SyntaxKind::FunctionDeclaration:
        case SyntaxKind::ArrowFunction:
        //
        case SyntaxKind::ClassDeclaration:
        case SyntaxKind::ClassExpression:
        case SyntaxKind::InterfaceDeclaration:
            return true;
        default:
            return false;
        }
    }
};
// every node but what is in a function or a class
class VisitorSkipFuncsAST : public FilterVisitorSkipFuncsAST<Node>
{
  public:
    VisitorSkipFuncsAST(std::function<void(Node)> functor) : FilterVisitorSkipFuncsAST<Node>(SyntaxKind::Unknown, functor)
    {
    }

  protected:
    virtual void visitTree(Node node) override
    {
        functor(node);
    }
};
// skips what has a `this` of its own (functions, methods, classes), not an arrow: an arrow's `this` is the code around it
template <typename T> class FilterVisitorSkipOwnThisAST : public FilterVisitorAST<T>
{
  public:
    FilterVisitorSkipOwnThisAST(SyntaxKind kind, std::function<void(T)> functor) : FilterVisitorAST<T>(kind, functor)
    {
    }

  protected:
    virtual bool isFiltered(Node node) override
    {
        SyntaxKind currentkind = node;
        switch (currentkind)
        {
        case SyntaxKind::MethodDeclaration:
        case SyntaxKind::Constructor:
        case SyntaxKind::GetAccessor:
        case SyntaxKind::SetAccessor:
        case SyntaxKind::FunctionExpression:
        case SyntaxKind::FunctionDeclaration:
        //
        case SyntaxKind::ClassDeclaration:
        case SyntaxKind::ClassExpression:
        case SyntaxKind::InterfaceDeclaration:
            return true;
        default:
            return false;
        }
    }
};
} // namespace ts

#endif // VISITOR_AST_H