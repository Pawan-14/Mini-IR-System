#!/usr/bin/env python3
"""
Mini Information Retrieval system:
- Reads text files from ./docs
- Builds dictionary and inverted index
- Supports Boolean queries with AND, OR, NOT and parentheses
"""

import os
import re
from collections import defaultdict, deque

DOCS_DIR = "docs"

def read_documents(docs_dir=DOCS_DIR):
    docs = {}
    for fname in sorted(os.listdir(docs_dir)):
        if fname.startswith('.'): continue
        path = os.path.join(docs_dir, fname)
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                docs[fname] = f.read().strip()
    return docs

def tokenize(text):
    # Lowercase, remove punctuation except keep internal apostrophes, split on whitespace
    text = text.lower()
    tokens = re.findall(r"[a-z0-9']+", text)
    return tokens

def build_dictionary_and_index(docs):
    dictionary = set()
    inverted_index = defaultdict(set)  # term -> set(docid)
    for docid, text in docs.items():
        tokens = tokenize(text)
        unique_tokens = set(tokens)
        for t in unique_tokens:
            dictionary.add(t)
            inverted_index[t].add(docid)
    return sorted(dictionary), {k: sorted(v) for k,v in inverted_index.items()}

# --- Boolean query parsing and evaluation ---

OPERATORS = {'and':2, 'or':1, 'not':3}  # precedence (higher number = higher precedence)
ASSOCIATIVITY = {'and':'left', 'or':'left', 'not':'right'}

def tokenize_query(query):
    q = query.lower()
    # space out parens
    q = q.replace('(', ' ( ').replace(')', ' ) ')
    parts = q.split()
    tokens = []
    for p in parts:
        if p in ('(',')'):
            tokens.append(p)
        elif p in ('and','or','not'):
            tokens.append(p)
        else:
            # treat as term (strip punctuation)
            term = re.findall(r"[a-z0-9']+", p)
            tokens.append(term[0] if term else "")
    return [t for t in tokens if t != ""]

def shunting_yard(tokens):
    """Convert to RPN using shunting-yard algorithm"""
    output = []
    stack = []
    for tok in tokens:
        if tok == '(':
            stack.append(tok)
        elif tok == ')':
            while stack and stack[-1] != '(':
                output.append(stack.pop())
            if stack and stack[-1] == '(':
                stack.pop()
        elif tok in OPERATORS:
            while stack and stack[-1] in OPERATORS:
                top = stack[-1]
                if (ASSOCIATIVITY[tok] == 'left' and OPERATORS[tok] <= OPERATORS[top]) or \
                   (ASSOCIATIVITY[tok] == 'right' and OPERATORS[tok] < OPERATORS[top]):
                    output.append(stack.pop())
                else:
                    break
            stack.append(tok)
        else:
            output.append(tok)  # term
    while stack:
        output.append(stack.pop())
    return output

def eval_rpn(rpn, inverted_index, all_docs_set):
    """Evaluate RPN expression where terms map to sets of docs"""
    stack = []
    for tok in rpn:
        if tok in OPERATORS:
            if tok == 'not':
                if not stack:
                    raise ValueError("Invalid query: NOT has no operand")
                a = stack.pop()
                stack.append(all_docs_set - a)
            else:
                if len(stack) < 2:
                    raise ValueError("Invalid query: binary operator needs two operands")
                b = stack.pop(); a = stack.pop()
                if tok == 'and':
                    stack.append(a & b)
                elif tok == 'or':
                    stack.append(a | b)
        else:
            # term -> set of docs containing it
            stack.append(set(inverted_index.get(tok, [])))
    if len(stack) != 1:
        raise ValueError("Invalid query: leftover stack")
    return stack[0]

def boolean_query(query, inverted_index, all_docs):
    tokens = tokenize_query(query)
    rpn = shunting_yard(tokens)
    result_set = eval_rpn(rpn, inverted_index, set(all_docs))
    return sorted(result_set)

def pretty_print_index(inv_index):
    print("Inverted index (term -> [docs]):")
    for t in sorted(inv_index.keys()):
        print(f"  {t:15} -> {inv_index[t]}")

def main():
    docs = read_documents()
    if not docs:
        print("No documents found in ./docs. Please add text files.")
        return
    print(f"Loaded {len(docs)} documents: {list(docs.keys())}\n")
    dictionary, inverted_index = build_dictionary_and_index(docs)
    print("Dictionary (unique sorted terms):")
    print(dictionary)
    print()
    pretty_print_index(inverted_index)
    print("\n--- Boolean Query Interface ---")
    all_docs = list(docs.keys())
    while True:
        q = input("\nEnter Boolean query (AND/OR/NOT, parentheses allowed) or 'exit': ").strip()
        if not q:
            continue
        if q.lower() in ('exit','quit'):
            print("Goodbye.")
            break
        try:
            res = boolean_query(q, inverted_index, all_docs)
            if res:
                print("Matching documents:", res)
                for r in res:
                    print(f"--- {r} ---")
                    print(docs[r][:200].replace('\n',' '))  # show snippet
            else:
                print("No matching documents.")
        except Exception as e:
            print("Query error:", e)

if __name__ == "__main__":
    main()
