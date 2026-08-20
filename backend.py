"""
====================================================================================================
PYTHON QA CHATBOT - BACKEND ARCHITECTURE & NLP RETRIEVAL ENGINE
====================================================================================================
Architecture & Job Requirements Addressed:
1. Separation of Concerns: Decoupled backend business logic, NLP engine, and data models from UI.
2. Data Layer: Strongly typed dataclasses for KnowledgeItems, Queries, Responses, and Analytics.
3. Advanced NLP Retrieval: Inverted index TF-IDF vectorizer, Cosine Similarity, Jaccard Keyword Boost,
   Levenshtein typo-tolerance, and O(1) Exact Alias Indexing.
4. Comprehensive Knowledge Base: 16+ core Python topics (Basics, OOP, Concurrency, GIL, AsyncIO, etc.).
5. Conversational Intent Engine: Handles greetings, identity, capabilities, thanks, and graceful fallbacks.
6. Session & History Management: Tracks multi-turn conversational state per session.
7. Performance & Analytics Engine: Sub-millisecond latency tracking, confidence distributions, query logging.
8. REST API Ready: Optional FastAPI integration for production client-server architecture.
====================================================================================================
"""

import time
import math
import re
import uuid
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Any, Optional, Set

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("PythonQAChatbot.Backend")


# ==================================================================================================
# 1. DATA SCHEMAS & DOMAIN MODELS
# ==================================================================================================

@dataclass
class KnowledgeItem:
    """Represents a single technical entry in the Knowledge Repository."""
    id: int
    category: str
    question: str
    aliases: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    answer: str = ""
    code_example: str = ""
    difficulty: str = "Intermediate"  # Beginner | Intermediate | Advanced
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QueryRequest:
    """Incoming user query envelope."""
    query: str
    session_id: str = "default_session"
    user_id: Optional[str] = None
    min_confidence: float = 0.20
    top_k_suggestions: int = 3


@dataclass
class QueryResponse:
    """Structured response payload returned by the NLP engine."""
    type: str  # 'match' | 'greeting' | 'fallback' | 'no_match'
    answer: str
    confidence: float
    question: Optional[str] = None
    code_example: Optional[str] = None
    category: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)
    item_id: Optional[int] = None
    response_time_ms: float = 0.0
    session_id: str = "default_session"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChatMessage:
    """Represents a conversational message in history."""
    role: str  # 'user' | 'assistant' | 'system'
    content: str
    code: Optional[str] = None
    confidence: Optional[float] = None
    category: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class AnalyticsSummary:
    """System-wide performance and query metrics."""
    total_queries: int
    successful_matches: int
    fallback_queries: int
    greeting_queries: int
    match_rate_pct: float
    average_confidence: float
    average_latency_ms: float
    top_categories: Dict[str, int]
    recent_activity_count: int


# ==================================================================================================
# 2. COMPREHENSIVE KNOWLEDGE REPOSITORY (16+ Core Python Topics)
# ==================================================================================================

DEFAULT_PYTHON_KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "id": 1,
        "category": "Basics & Data Types",
        "difficulty": "Beginner",
        "question": "What are the core data types in Python?",
        "aliases": [
            "python data types",
            "what data types does python support",
            "basic types in python",
            "primitive types in python",
            "built in data types"
        ],
        "keywords": ["data", "types", "int", "float", "str", "bool", "list", "dict", "tuple", "set", "primitive"],
        "answer": (
            "Python has several built-in core data types categorized as follows:\n\n"
            "- **Numeric**: `int` (integers), `float` (floating-point numbers), `complex` (complex numbers)\n"
            "- **Sequence**: `str` (strings), `list` (ordered mutable sequences), `tuple` (ordered immutable sequences)\n"
            "- **Mapping**: `dict` (key-value pairs)\n"
            "- **Set Types**: `set` (unordered unique collections), `frozenset` (immutable sets)\n"
            "- **Boolean**: `bool` (`True` or `False`)\n"
            "- **Binary**: `bytes`, `bytearray`, `memoryview`\n"
            "- **None Type**: `NoneType` representing the absence of a value."
        ),
        "code_example": (
            "# Examples of Python Core Data Types\n"
            "age = 25                   # int\n"
            "price = 19.99              # float\n"
            "name = 'Python'            # str\n"
            "is_active = True           # bool\n"
            "fruits = ['apple', 'banana'] # list (mutable)\n"
            "point = (10, 20)           # tuple (immutable)\n"
            "user = {'id': 1, 'role': 'admin'} # dict\n"
            "unique_ids = {101, 102}    # set"
        ),
        "tags": ["basics", "types", "primitives"]
    },
    {
        "id": 2,
        "category": "Data Structures",
        "difficulty": "Beginner",
        "question": "What is the difference between a list and a tuple in Python?",
        "aliases": [
            "difference between list and tuple",
            "list vs tuple",
            "when to use tuple instead of list",
            "compare list and tuple",
            "tuples and lists difference"
        ],
        "keywords": ["list", "tuple", "mutable", "immutable", "difference", "performance", "brackets", "memory"],
        "answer": (
            "The key differences between **Lists** and **Tuples** are:\n\n"
            "1. **Mutability**: Lists are *mutable* (elements can be added, removed, or changed). Tuples are *immutable* (cannot be altered after creation).\n"
            "2. **Syntax**: Lists use square brackets `[1, 2]`, while tuples use parentheses `(1, 2)`.\n"
            "3. **Performance & Memory**: Tuples are more memory-efficient and slightly faster to iterate over.\n"
            "4. **Dictionary Keys**: Tuples can be used as dictionary keys (if all elements are hashable); lists cannot.\n"
            "5. **Use Case**: Use lists for homogeneous collections of changing items; use tuples for heterogeneous fixed records."
        ),
        "code_example": (
            "# List: Mutable\n"
            "my_list = [1, 2, 3]\n"
            "my_list.append(4)     # Allowed -> [1, 2, 3, 4]\n"
            "my_list[0] = 99       # Allowed -> [99, 2, 3, 4]\n\n"
            "# Tuple: Immutable\n"
            "my_tuple = (1, 2, 3)\n"
            "# my_tuple.append(4)  # AttributeError: 'tuple' object has no attribute 'append'\n"
            "# my_tuple[0] = 99    # TypeError: 'tuple' object does not support item assignment"
        ),
        "tags": ["data-structures", "tuples", "lists"]
    },
    {
        "id": 3,
        "category": "Data Structures",
        "difficulty": "Intermediate",
        "question": "What is a dictionary and how do you use it?",
        "aliases": [
            "python dictionary",
            "how do dicts work",
            "what is a dict in python",
            "key value pairs in python",
            "hashmap in python"
        ],
        "keywords": ["dictionary", "dict", "key", "value", "hashmap", "lookup", "get", "items", "keys"],
        "answer": (
            "A **Dictionary (`dict`)** in Python is an associative, mutable collection of key-value pairs.\n\n"
            "- **Characteristics**: Keys must be unique and immutable/hashable (`str`, `int`, `tuple`), while values can be any data type.\n"
            "- **Complexity**: Average $O(1)$ time complexity for lookups, insertions, and deletions via hash tables.\n"
            "- **Order**: Preserves insertion order (guaranteed since Python 3.7)."
        ),
        "code_example": (
            "# Creating and manipulating a dictionary\n"
            "student = {'name': 'Alice', 'grade': 'A', 'age': 20}\n\n"
            "# Safe value access using .get()\n"
            "name = student.get('name')           # 'Alice'\n"
            "major = student.get('major', 'CS')   # 'CS' default fallback\n\n"
            "# Updating and iterating\n"
            "student['gpa'] = 3.9\n"
            "for key, val in student.items():\n"
            "    print(f'{key}: {val}')"
        ),
        "tags": ["data-structures", "dict", "hashmap"]
    },
    {
        "id": 4,
        "category": "Control Flow & Syntax",
        "difficulty": "Beginner",
        "question": "What is a list comprehension and how does it work?",
        "aliases": [
            "list comprehension in python",
            "how to use list comprehension",
            "syntax of list comprehension",
            "explain list comprehension",
            "comprehensions in python"
        ],
        "keywords": ["list", "comprehension", "syntax", "loop", "filter", "inline", "concise", "transform"],
        "answer": (
            "A **List Comprehension** provides a concise, readable way to construct lists from existing iterables.\n\n"
            "**Syntax:** `[expression for item in iterable if condition]`\n\n"
            "**Advantages:** Cleaner syntax, more pythonic, and faster execution than standard `for` loops with `.append()`."
        ),
        "code_example": (
            "# Traditional for-loop\n"
            "squares = []\n"
            "for x in range(10):\n"
            "    if x % 2 == 0:\n"
            "        squares.append(x**2)\n\n"
            "# Equivalent List Comprehension\n"
            "squares_comp = [x**2 for x in range(10) if x % 2 == 0]\n"
            "print(squares_comp)  # Output: [0, 4, 16, 36, 64]"
        ),
        "tags": ["syntax", "comprehensions", "loops"]
    },
    {
        "id": 5,
        "category": "Functions & Scope",
        "difficulty": "Intermediate",
        "question": "What are *args and **kwargs in Python functions?",
        "aliases": [
            "args and kwargs",
            "what is *args and **kwargs",
            "variable arguments in python",
            "positional and keyword arguments",
            "unpacking arguments"
        ],
        "keywords": ["args", "kwargs", "arguments", "parameters", "unpacking", "asterisk", "function", "varargs"],
        "answer": (
            "`*args` and `**kwargs` enable functions to accept an arbitrary number of arguments:\n\n"
            "- `*args` (Positional Variable Arguments): Packs positional arguments into a **tuple**.\n"
            "- `**kwargs` (Keyword Variable Arguments): Packs keyword arguments into a **dictionary**."
        ),
        "code_example": (
            "def demo_func(*args, **kwargs):\n"
            "    print('Positional arguments (tuple):', args)\n"
            "    print('Keyword arguments (dict):', kwargs)\n\n"
            "# Calling with dynamic arguments\n"
            "demo_func(1, 2, 'hello', name='Bob', role='Engineer')\n"
            "# Output:\n"
            "# Positional: (1, 2, 'hello')\n"
            "# Keyword: {'name': 'Bob', 'role': 'Engineer'}"
        ),
        "tags": ["functions", "args", "kwargs"]
    },
    {
        "id": 6,
        "category": "Functions & Scope",
        "difficulty": "Intermediate",
        "question": "What is a lambda function in Python?",
        "aliases": [
            "python lambda",
            "anonymous function",
            "how to use lambda",
            "what is anonymous function in python",
            "lambda expression"
        ],
        "keywords": ["lambda", "anonymous", "inline", "function", "map", "filter", "sorted", "expression"],
        "answer": (
            "A **Lambda Function** is a compact, anonymous function declared inline using the `lambda` keyword.\n\n"
            "**Syntax:** `lambda arguments: expression`\n\n"
            "- Can accept any number of arguments, but can evaluate only **one single expression**.\n"
            "- Ideal for short-lived helper functions inside `map()`, `filter()`, or `sorted(key=...)`."
        ),
        "code_example": (
            "# Standard function vs Lambda\n"
            "add = lambda a, b: a + b\n"
            "print(add(5, 3))  # Output: 8\n\n"
            "# Practical usage: Sorting tuples by second element\n"
            "pairs = [(1, 'one'), (3, 'three'), (2, 'two')]\n"
            "pairs.sort(key=lambda x: x[0])\n"
            "print(pairs)  # Output: [(1, 'one'), (2, 'two'), (3, 'three')]"
        ),
        "tags": ["functions", "lambda", "functional"]
    },
    {
        "id": 7,
        "category": "Advanced Python",
        "difficulty": "Advanced",
        "question": "What are decorators in Python and how do they work?",
        "aliases": [
            "python decorators",
            "how decorators work",
            "what is a decorator",
            "function decorator in python",
            "@decorator syntax",
            "wrap functions python"
        ],
        "keywords": ["decorator", "wrapper", "closure", "function", "@", "higher-order", "modify", "functools"],
        "answer": (
            "A **Decorator** is a structural design pattern in Python that dynamically extends or modifies the behavior of a callable (function or method) without altering its code.\n\n"
            "Decorators are higher-order functions taking a function as input and returning a wrapped function."
        ),
        "code_example": (
            "import time\n"
            "from functools import wraps\n\n"
            "def execution_timer(func):\n"
            "    @wraps(func)\n"
            "    def wrapper(*args, **kwargs):\n"
            "        start = time.perf_counter()\n"
            "        result = func(*args, **kwargs)\n"
            "        duration = time.perf_counter() - start\n"
            "        print(f'{func.__name__} took {duration:.6f}s')\n"
            "        return result\n"
            "    return wrapper\n\n"
            "@execution_timer\n"
            "def compute():\n"
            "    return sum(i**2 for i in range(100_000))\n\n"
            "compute()"
        ),
        "tags": ["advanced", "decorators", "metaprogramming"]
    },
    {
        "id": 8,
        "category": "Advanced Python",
        "difficulty": "Advanced",
        "question": "What is the difference between a generator and a regular function?",
        "aliases": [
            "python generator vs function",
            "what is yield in python",
            "how do generators work",
            "yield vs return",
            "generator functions iterators"
        ],
        "keywords": ["generator", "yield", "return", "iterator", "memory", "lazy", "stream", "next"],
        "answer": (
            "A **Generator** produces an iterator stream that computes values on demand (*lazy evaluation*):\n\n"
            "- Regular functions use `return` to emit a value and terminate immediately.\n"
            "- Generators use `yield` to pause execution, saving local state for subsequent `.next()` calls.\n"
            "- **Memory Benefit**: Only one item is held in RAM at a time, avoiding memory overflow on large datasets."
        ),
        "code_example": (
            "# Fibonacci generator with yield\n"
            "def fibonacci_gen(limit):\n"
            "    a, b = 0, 1\n"
            "    while a < limit:\n"
            "        yield a\n"
            "        a, b = b, a + b\n\n"
            "# Lazily iterating through stream\n"
            "for val in fibonacci_gen(50):\n"
            "    print(val, end=' ')  # Output: 0 1 1 2 3 5 8 13 21 34"
        ),
        "tags": ["advanced", "generators", "yield", "memory"]
    },
    {
        "id": 9,
        "category": "OOP (Object-Oriented Programming)",
        "difficulty": "Intermediate",
        "question": "How does Object-Oriented Programming (OOP) work in Python?",
        "aliases": [
            "python oop concepts",
            "classes and objects in python",
            "explain oop in python",
            "inheritance polymorphism encapsulation",
            "object oriented python"
        ],
        "keywords": ["oop", "class", "object", "self", "init", "inheritance", "polymorphism", "encapsulation", "abstraction"],
        "answer": (
            "Python implements Object-Oriented Programming (OOP) around 4 fundamental pillars:\n\n"
            "1. **Classes & Objects**: Blueprint definition (`class`) and instantiated structures (`object`).\n"
            "2. **Encapsulation**: Grouping state and methods; private variables use `_` or `__` prefixes.\n"
            "3. **Inheritance**: Creating child classes reusing parent class attributes and methods.\n"
            "4. **Polymorphism**: Common interfaces for different underlying forms (Duck Typing & Method Overriding)."
        ),
        "code_example": (
            "class Employee:\n"
            "    def __init__(self, name: str, salary: float):\n"
            "        self.name = name\n"
            "        self._salary = salary  # Protected attribute\n\n"
            "    def calculate_bonus(self) -> float:\n"
            "        return self._salary * 0.10\n\n"
            "class Manager(Employee):\n"
            "    def calculate_bonus(self) -> float:  # Method Overriding\n"
            "        return self._salary * 0.25\n\n"
            "mgr = Manager('Sarah', 120_000)\n"
            "print(f'{mgr.name} Bonus: ${mgr.calculate_bonus()}')"
        ),
        "tags": ["oop", "classes", "inheritance", "polymorphism"]
    },
    {
        "id": 10,
        "category": "Error & Exception Handling",
        "difficulty": "Beginner",
        "question": "How do you handle exceptions and errors in Python?",
        "aliases": [
            "exception handling in python",
            "try except finally",
            "how to catch errors in python",
            "try except block",
            "error handling python"
        ],
        "keywords": ["try", "except", "finally", "else", "raise", "exception", "error", "catch", "handling"],
        "answer": (
            "Exceptions in Python are handled safely using `try`, `except`, `else`, and `finally` blocks:\n\n"
            "- `try`: Code segment that might raise an exception.\n"
            "- `except`: Code executed if a specific exception is encountered.\n"
            "- `else`: Code executed only if **no exception** occurred in `try`.\n"
            "- `finally`: Cleanup code that runs unconditionally (closing resources/connections)."
        ),
        "code_example": (
            "def safe_divide(a: float, b: float) -> str:\n"
            "    try:\n"
            "        result = a / b\n"
            "    except ZeroDivisionError:\n"
            "        return 'Error: Division by zero is undefined.'\n"
            "    except TypeError as e:\n"
            "        return f'Error: Invalid argument type ({e}).'\n"
            "    else:\n"
            "        return f'Result: {result}'\n"
            "    finally:\n"
            "        print('Execution of safe_divide completed.')\n\n"
            "print(safe_divide(10, 2))"
        ),
        "tags": ["errors", "exceptions", "try-except"]
    },
    {
        "id": 11,
        "category": "File Handling & I/O",
        "difficulty": "Beginner",
        "question": "How do you read and write files safely in Python?",
        "aliases": [
            "file handling in python",
            "read write files python",
            "with open statement",
            "context manager for files",
            "how to open file"
        ],
        "keywords": ["file", "open", "read", "write", "with", "context", "manager", "io", "safely"],
        "answer": (
            "The standard and safe way to handle files in Python is using the `with open(...)` **Context Manager**.\n\n"
            "The context manager guarantees that file descriptors are properly closed even if runtime exceptions occur."
        ),
        "code_example": (
            "# Writing text to file safely\n"
            "with open('output.txt', 'w', encoding='utf-8') as f:\n"
            "    f.write('Line 1: Python QA\\nLine 2: Enterprise Backend\\n')\n\n"
            "# Reading line by line\n"
            "with open('output.txt', 'r', encoding='utf-8') as f:\n"
            "    for line in f:\n"
            "        print(line.strip())"
        ),
        "tags": ["files", "io", "context-manager"]
    },
    {
        "id": 12,
        "category": "Advanced Python",
        "difficulty": "Advanced",
        "question": "What is the Global Interpreter Lock (GIL) in Python?",
        "aliases": [
            "what is python gil",
            "global interpreter lock",
            "multithreading and gil",
            "why python has gil",
            "gil explanation"
        ],
        "keywords": ["gil", "global", "interpreter", "lock", "thread", "multiprocessing", "cpython", "concurrency", "cpu"],
        "answer": (
            "The **Global Interpreter Lock (GIL)** is a mutex lock in CPython ensuring only one native thread executes Python bytecode at any moment.\n\n"
            "- **CPU-Bound Tasks**: Multithreading does not yield multi-core speedup; use `multiprocessing` to spawn independent OS processes.\n"
            "- **I/O-Bound Tasks**: Multithreading and `asyncio` are effective because the GIL is released during network or disk waits."
        ),
        "code_example": (
            "# Bypassing GIL for CPU tasks with multiprocessing\n"
            "from multiprocessing import Pool\n\n"
            "def calculate_square(n):\n"
            "    return n * n\n\n"
            "if __name__ == '__main__':\n"
            "    with Pool(processes=4) as pool:\n"
            "        results = pool.map(calculate_square, [10, 20, 30, 40])\n"
            "        print('Multiprocessing Results:', results)"
        ),
        "tags": ["gil", "concurrency", "multiprocessing", "threading"]
    },
    {
        "id": 13,
        "category": "Concurrency & Async",
        "difficulty": "Advanced",
        "question": "What is AsyncIO and how do async/await work in Python?",
        "aliases": [
            "asyncio in python",
            "how async await works",
            "asynchronous programming python",
            "coroutines in python",
            "event loop python"
        ],
        "keywords": ["async", "await", "asyncio", "coroutine", "event", "loop", "concurrent", "non-blocking", "io"],
        "answer": (
            "**`asyncio`** is Python's built-in library for writing concurrent code using the `async`/`await` syntax and an **Event Loop**.\n\n"
            "- **Cooperative Multitasking**: Coroutines yield control voluntarily at `await` points.\n"
            "- **Best For**: High-concurrency I/O operations (HTTP APIs, database connections, web scraping) with minimal memory overhead."
        ),
        "code_example": (
            "import asyncio\n\n"
            "async def fetch_user_data(user_id: int):\n"
            "    print(f'Fetching user {user_id}...')\n"
            "    await asyncio.sleep(1)  # Non-blocking sleep\n"
            "    return {'id': user_id, 'status': 'active'}\n\n"
            "async def main():\n"
            "    # Run multiple fetch tasks concurrently\n"
            "    results = await asyncio.gather(\n"
            "        fetch_user_data(101),\n"
            "        fetch_user_data(102)\n"
            "    )\n"
            "    print('Results:', results)\n\n"
            "asyncio.run(main())"
        ),
        "tags": ["async", "asyncio", "concurrency"]
    },
    {
        "id": 14,
        "category": "Memory & Performance",
        "difficulty": "Advanced",
        "question": "How does memory management and garbage collection work in Python?",
        "aliases": [
            "python memory management",
            "garbage collection in python",
            "how python manages memory",
            "reference counting python",
            "gc module python"
        ],
        "keywords": ["memory", "garbage", "collection", "gc", "reference", "counting", "cyclic", "heap", "allocator"],
        "answer": (
            "Python manages memory automatically using two primary mechanisms:\n\n"
            "1. **Reference Counting**: Every object tracks how many references point to it. When the count hits `0`, memory is freed immediately.\n"
            "2. **Generational Cyclic Garbage Collector (`gc`)**: Detects and cleans isolated reference cycles (e.g., A -> B -> A) divided into 3 generations (Gen 0, Gen 1, Gen 2).\n"
            "3. **PyMalloc**: Specialized small-object allocator for objects $\\le 512$ bytes."
        ),
        "code_example": (
            "import sys\n"
            "import gc\n\n"
            "a = [1, 2, 3]\n"
            "print('Ref count:', sys.getrefcount(a) - 1)  # Initial count\n\n"
            "b = a\n"
            "print('Ref count after alias:', sys.getrefcount(a) - 1)  # Incremented\n\n"
            "# Manual GC inspection\n"
            "print('GC Generation Counts:', gc.get_count())\n"
            "gc.collect()  # Force full garbage collection"
        ),
        "tags": ["memory", "gc", "performance"]
    },
    {
        "id": 15,
        "category": "Type System & Quality",
        "difficulty": "Intermediate",
        "question": "What are Type Hints and Annotations in Python?",
        "aliases": [
            "type hinting in python",
            "type annotations",
            "typing module python",
            "how to use type hints",
            "mypy static typing"
        ],
        "keywords": ["type", "hints", "annotations", "typing", "optional", "union", "mypy", "static", "type checking"],
        "answer": (
            "**Type Hints** (introduced in Python 3.5 via PEP 484) allow developers to declare expected types for function arguments, return values, and variables.\n\n"
            "- **Runtime**: Hints are ignored at runtime by Python itself (not enforced dynamically).\n"
            "- **Benefits**: Drastically improves IDE autocomplete, self-documenting codebases, and allows static analysis using tools like `mypy` or `pyright`."
        ),
        "code_example": (
            "from typing import List, Dict, Optional, Union\n\n"
            "def calculate_total(\n"
            "    prices: List[float],\n"
            "    tax_rate: float = 0.05,\n"
            "    discount: Optional[float] = None\n"
            ") -> float:\n"
            "    subtotal = sum(prices)\n"
            "    if discount:\n"
            "        subtotal -= discount\n"
            "    return round(subtotal * (1 + tax_rate), 2)\n\n"
            "print(calculate_total([19.99, 49.50], discount=5.0))"
        ),
        "tags": ["typing", "type-hints", "quality"]
    },
    {
        "id": 16,
        "category": "Advanced Python",
        "difficulty": "Advanced",
        "question": "What are Dunder (Magic) methods in Python?",
        "aliases": [
            "dunder methods in python",
            "magic methods python",
            "special methods python",
            "__init__ __str__ __repr__",
            "operator overloading python"
        ],
        "keywords": ["dunder", "magic", "methods", "str", "repr", "len", "eq", "init", "operator", "overloading"],
        "answer": (
            "**Dunder Methods** (short for *Double Underscore* methods, also known as Magic Methods) allow user-defined classes to hook into Python's built-in syntax and operators.\n\n"
            "- `__init__`: Constructor for instance initialization.\n"
            "- `__str__` & `__repr__`: Human-readable and developer-oriented string representations.\n"
            "- `__len__`: Hook for `len(obj)`.\n"
            "- `__getitem__`: Hook for bracket indexing `obj[key]`.\n"
            "- `__add__`, `__eq__`: Operator overloading for `+`, `==`."
        ),
        "code_example": (
            "class Vector2D:\n"
            "    def __init__(self, x: float, y: float):\n"
            "        self.x = x\n"
            "        self.y = y\n\n"
            "    def __repr__(self) -> str:\n"
            "        return f'Vector2D({self.x}, {self.y})'\n\n"
            "    def __add__(self, other: 'Vector2D') -> 'Vector2D':\n"
            "        return Vector2D(self.x + other.x, self.y + other.y)\n\n"
            "v1 = Vector2D(2, 3)\n"
            "v2 = Vector2D(4, 1)\n"
            "print(v1 + v2)  # Output: Vector2D(6, 4)"
        ),
        "tags": ["dunder", "magic-methods", "oop"]
    }
]


# ==================================================================================================
# 3. KNOWLEDGE BASE REPOSITORY (Data Access & Management Layer)
# ==================================================================================================

class KnowledgeRepository:
    """Manages knowledge item storage, retrieval, filtering, and indexing."""

    def __init__(self, initial_data: Optional[List[Dict[str, Any]]] = None):
        raw_items = initial_data or DEFAULT_PYTHON_KNOWLEDGE_BASE
        self._items: Dict[int, KnowledgeItem] = {}
        for item_dict in raw_items:
            item = KnowledgeItem(
                id=item_dict["id"],
                category=item_dict.get("category", "General"),
                question=item_dict.get("question", ""),
                aliases=item_dict.get("aliases", []),
                keywords=item_dict.get("keywords", []),
                answer=item_dict.get("answer", ""),
                code_example=item_dict.get("code_example", ""),
                difficulty=item_dict.get("difficulty", "Intermediate"),
                tags=item_dict.get("tags", [])
            )
            self._items[item.id] = item

    def get_all(self) -> List[KnowledgeItem]:
        return list(self._items.values())

    def get_by_id(self, item_id: int) -> Optional[KnowledgeItem]:
        return self._items.get(item_id)

    def get_categories(self) -> List[str]:
        return sorted(list({item.category for item in self._items.values()}))

    def filter_by_category(self, category: str) -> List[KnowledgeItem]:
        if category.lower() in ("all", "all topics", ""):
            return self.get_all()
        return [item for item in self._items.values() if item.category == category]

    def add_item(self, item: KnowledgeItem) -> None:
        if item.id in self._items:
            raise ValueError(f"KnowledgeItem with ID {item.id} already exists.")
        self._items[item.id] = item

    def count(self) -> int:
        return len(self._items)


# ==================================================================================================
# 4. CONVERSATIONAL INTENT HANDLER
# ==================================================================================================

class ConversationalIntentEngine:
    """Classifies and fulfills conversational, meta, and non-technical user queries."""

    INTENT_RESPONSES: Dict[str, str] = {
        "hi": "👋 **Hello!** I'm your dedicated Python QA Assistant. Ask me anything about Python syntax, OOP, data structures, or advanced concepts!",
        "hello": "👋 **Hi there!** How can I assist you with your Python development or interview preparation today?",
        "hey": "👋 **Hey!** Ready to explore Python. What topic would you like to ask about?",
        "greetings": "👋 **Greetings!** How can I help you master Python concepts today?",
        "help": (
            "💡 **Here are some questions you can ask me:**\n\n"
            "- *What is the difference between a list and a tuple?*\n"
            "- *How do decorators work in Python?*\n"
            "- *What is the Global Interpreter Lock (GIL)?*\n"
            "- *Explain *args and **kwargs with code examples.*\n"
            "- *What is AsyncIO and how do coroutines work?*\n"
            "- *How does memory management and garbage collection work?*"
        ),
        "who are you": (
            "🤖 I am an **Intelligent Python QA Chatbot & Technical Assistant**, "
            "designed to provide clear explanations, code examples, and interview-ready answers."
        ),
        "what can you do": (
            "🚀 I can answer questions across 16+ core Python domains including Data Structures, "
            "Object-Oriented Programming (OOP), Concurrency, Memory Management, Dunder methods, and Best Practices."
        ),
        "thanks": "🎉 You're very welcome! Feel free to ask more Python questions whenever you need.",
        "thank you": "✨ Happy to help! Let me know if you run into any other Python coding challenges.",
        "bye": "👋 Goodbye! Happy coding with Python!",
        "goodbye": "👋 Have a great coding session! Feel free to return anytime for Python guidance."
    }

    @classmethod
    def match(cls, clean_text: str) -> Optional[str]:
        """Checks for direct or substring conversational intent match."""
        # 1. Exact match
        if clean_text in cls.INTENT_RESPONSES:
            return cls.INTENT_RESPONSES[clean_text]

        # 2. Punctuation stripped match
        normalized = re.sub(r"[^a-zA-Z0-9\s]", "", clean_text).strip()
        if normalized in cls.INTENT_RESPONSES:
            return cls.INTENT_RESPONSES[normalized]

        # 3. Simple leading intent checks
        if clean_text.startswith(("hi ", "hello ", "hey ", "thanks ")):
            first_word = clean_text.split()[0]
            if first_word in cls.INTENT_RESPONSES:
                return cls.INTENT_RESPONSES[first_word]

        return None


# ==================================================================================================
# 5. ADVANCED NLP & RETRIEVAL MATCHING ENGINE
# ==================================================================================================

class NLPQAEngine:
    """
    Production-grade NLP Vector Space Matching Engine implementing:
    - Text Tokenization & Stopword Filtering
    - Character-level Levenshtein / Jaccard Typo Tolerance
    - TF-IDF Document Indexing with Inverted Vectors
    - Cosine Similarity & Keyword Overlap Hybrid Scoring
    - O(1) Exact Alias Hashing
    - Confidence Thresholding & Dynamic Suggestion Ranking
    """

    STOPWORDS: Set[str] = {
        "a", "about", "above", "after", "again", "all", "am", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
        "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each",
        "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
        "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "with", "would", "you", "your", "yours", "yourself", "yourselves",
        "tell", "explain", "describe", "give", "show", "example", "please"
    }

    def __init__(self, repository: KnowledgeRepository):
        self.repository = repository
        self.items: List[KnowledgeItem] = []
        self.documents: List[str] = []
        self.doc_tokens: List[List[str]] = []
        self.idf: Dict[str, float] = {}
        self.tfidf_matrix: List[Dict[str, float]] = []
        self.alias_map: Dict[str, int] = {}  # O(1) alias to index lookup
        self.rebuild_index()

    def tokenize(self, text: str) -> List[str]:
        """Normalizes and extracts alphanumeric and Python special symbol tokens."""
        text = text.lower()
        # Keep tokens like *args, **kwargs, __init__, __str__
        cleaned = re.sub(r"[^a-zA-Z0-9_*]", " ", text)
        tokens = cleaned.split()
        return [t for t in tokens if len(t) > 1 and t not in self.STOPWORDS]

    def _levenshtein_similarity(self, s1: str, s2: str) -> float:
        """Computes normalized Levenshtein similarity for typo tolerance."""
        if s1 == s2:
            return 1.0
        len1, len2 = len(s1), len(s2)
        if len1 == 0 or len2 == 0:
            return 0.0

        # Matrix dynamic programming
        dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
        for i in range(len1 + 1):
            dp[i][0] = i
        for j in range(len2 + 1):
            dp[0][j] = j

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,       # deletion
                    dp[i][j - 1] + 1,       # insertion
                    dp[i - 1][j - 1] + cost # substitution
                )

        distance = dp[len1][len2]
        max_len = max(len1, len2)
        return 1.0 - (distance / max_len)

    def rebuild_index(self) -> None:
        """Builds inverted TF-IDF matrix and alias lookup map."""
        self.items = self.repository.get_all()
        self.documents = []
        self.doc_tokens = []
        self.alias_map = {}

        for idx, item in enumerate(self.items):
            # Index exact aliases
            self.alias_map[item.question.strip().lower()] = idx
            for alias in item.aliases:
                self.alias_map[alias.strip().lower()] = idx

            # Combine textual representations with weighted emphasis
            combined_text = (
                f"{item.question} " * 3 +
                " ".join(item.aliases) * 2 + " " +
                " ".join(item.keywords) * 2 + " " +
                item.category + " " +
                item.answer
            )
            tokens = self.tokenize(combined_text)
            self.documents.append(combined_text)
            self.doc_tokens.append(tokens)

        # Calculate Document Frequencies (DF)
        num_docs = len(self.documents)
        df: Dict[str, int] = {}
        for tokens in self.doc_tokens:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1

        # Smooth Inverse Document Frequency (IDF)
        self.idf = {
            token: math.log((num_docs + 1.0) / (count + 1.0)) + 1.0
            for token, count in df.items()
        }

        # Build Normalized TF-IDF Vectors
        self.tfidf_matrix = [self._vectorize(tokens) for tokens in self.doc_tokens]
        logger.info(f"NLP Engine indexed {num_docs} items with vocabulary size {len(self.idf)}")

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        """Creates an L2-normalized TF-IDF vector."""
        tf: Dict[str, float] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1.0

        vector: Dict[str, float] = {}
        norm_sq = 0.0
        for t, count in tf.items():
            weight = (1.0 + math.log(count)) * self.idf.get(t, 1.0)
            vector[t] = weight
            norm_sq += weight ** 2

        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        return {t: w / norm for t, w in vector.items()}

    def _cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """Calculates cosine similarity between two sparse vectors."""
        score = 0.0
        for term, weight in vec1.items():
            if term in vec2:
                score += weight * vec2[term]
        return score

    def search(self, user_query: str, min_confidence: float = 0.20, top_k: int = 3) -> QueryResponse:
        """Executes full NLP retrieval pipeline against user query."""
        start_time = time.perf_counter()
        clean_query = user_query.strip().lower()

        # Phase 1: Handle Conversational Intents
        canned_response = ConversationalIntentEngine.match(clean_query)
        if canned_response:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return QueryResponse(
                type="greeting",
                answer=canned_response,
                confidence=1.0,
                question=user_query,
                category="Conversation",
                response_time_ms=round(elapsed_ms, 2)
            )

        # Phase 2: Exact Alias Fast-Path (O(1))
        if clean_query in self.alias_map:
            match_idx = self.alias_map[clean_query]
            matched_item = self.items[match_idx]
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            suggestions = [
                self.items[i].question for i in range(len(self.items)) if i != match_idx
            ][:top_k]
            return QueryResponse(
                type="match",
                answer=matched_item.answer,
                confidence=1.0,
                question=matched_item.question,
                code_example=matched_item.code_example,
                category=matched_item.category,
                item_id=matched_item.id,
                suggestions=suggestions,
                response_time_ms=round(elapsed_ms, 2)
            )

        # Phase 3: Tokenization & Vector Space Search
        query_tokens = self.tokenize(user_query)
        if not query_tokens:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return QueryResponse(
                type="no_match",
                answer="Please ask a specific Python question (e.g., 'What is a decorator?', 'List vs Tuple', 'Explain GIL').",
                confidence=0.0,
                suggestions=[item.question for item in self.items[:top_k]],
                response_time_ms=round(elapsed_ms, 2)
            )

        query_vec = self._vectorize(query_tokens)

        # Phase 4: Hybrid Scoring (Cosine Similarity + Keyword Jaccard + Typo Tolerance)
        scored_candidates: List[Tuple[int, float]] = []
        for idx, doc_vec in enumerate(self.tfidf_matrix):
            cos_sim = self._cosine_similarity(query_vec, doc_vec)

            # Keyword Jaccard Overlap
            kb_keywords = set(self.items[idx].keywords)
            query_set = set(query_tokens)
            overlap_count = len(query_set & kb_keywords)
            keyword_boost = 0.15 * (overlap_count / max(len(query_set), 1))

            # Fuzzy Typo Check for short single/double token queries
            fuzzy_boost = 0.0
            for q_tok in query_tokens:
                for kw in self.items[idx].keywords:
                    sim = self._levenshtein_similarity(q_tok, kw)
                    if sim >= 0.82:
                        fuzzy_boost = max(fuzzy_boost, 0.10)

            total_score = min(1.0, (cos_sim * 0.75) + keyword_boost + fuzzy_boost)
            scored_candidates.append((idx, total_score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        best_idx, best_score = scored_candidates[0]
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Phase 5: Confidence Thresholding & Response Packaging
        if best_score >= min_confidence:
            best_item = self.items[best_idx]
            related_questions = [
                self.items[idx].question for idx, _ in scored_candidates[1:top_k + 1]
            ]
            return QueryResponse(
                type="match",
                answer=best_item.answer,
                confidence=round(best_score, 2),
                question=best_item.question,
                code_example=best_item.code_example,
                category=best_item.category,
                item_id=best_item.id,
                suggestions=related_questions,
                response_time_ms=round(elapsed_ms, 2)
            )
        else:
            top_suggestions = [
                self.items[idx].question for idx, _ in scored_candidates[:top_k]
            ]
            return QueryResponse(
                type="fallback",
                answer="I couldn't find an exact match for your question in my knowledge base. Did you mean one of the following topics?",
                confidence=round(best_score, 2),
                suggestions=top_suggestions,
                response_time_ms=round(elapsed_ms, 2)
            )


# ==================================================================================================
# 6. SESSION & CONVERSATION HISTORY MANAGER
# ==================================================================================================

class SessionManager:
    """Tracks multi-turn conversation sessions and message buffers."""

    def __init__(self):
        self._sessions: Dict[str, List[ChatMessage]] = {}

    def get_history(self, session_id: str = "default_session") -> List[ChatMessage]:
        if session_id not in self._sessions:
            self._sessions[session_id] = [
                ChatMessage(
                    role="assistant",
                    content="👋 **Hello! I am your Personal Python QA Chatbot.**\n\nAsk me any question regarding Python syntax, data types, OOP, functions, or best practices!",
                    confidence=1.0,
                    category="Welcome"
                )
            ]
        return self._sessions[session_id]

    def append_message(self, session_id: str, message: ChatMessage) -> None:
        if session_id not in self._sessions:
            self.get_history(session_id)
        self._sessions[session_id].append(message)

    def clear_history(self, session_id: str = "default_session") -> None:
        self._sessions[session_id] = [
            ChatMessage(
                role="assistant",
                content="Chat history cleared. How can I help you with Python today?",
                confidence=1.0,
                category="Welcome"
            )
        ]


# ==================================================================================================
# 7. ANALYTICS & PERFORMANCE MONITOR
# ==================================================================================================

class AnalyticsEngine:
    """Monitors chatbot performance, match metrics, latency, and query patterns."""

    def __init__(self):
        self._logs: List[Dict[str, Any]] = []

    def record_query(self, user_query: str, response: QueryResponse, session_id: str) -> None:
        self._logs.append({
            "id": str(uuid.uuid4()),
            "query": user_query,
            "type": response.type,
            "confidence": response.confidence,
            "category": response.category,
            "response_time_ms": response.response_time_ms,
            "timestamp": response.timestamp,
            "session_id": session_id
        })

    def get_summary(self) -> AnalyticsSummary:
        total = len(self._logs)
        if total == 0:
            return AnalyticsSummary(
                total_queries=0,
                successful_matches=0,
                fallback_queries=0,
                greeting_queries=0,
                match_rate_pct=100.0,
                average_confidence=1.0,
                average_latency_ms=0.0,
                top_categories={},
                recent_activity_count=0
            )

        matches = sum(1 for log in self._logs if log["type"] == "match")
        fallbacks = sum(1 for log in self._logs if log["type"] == "fallback")
        greetings = sum(1 for log in self._logs if log["type"] == "greeting")
        avg_conf = sum(log["confidence"] for log in self._logs) / total
        avg_latency = sum(log["response_time_ms"] for log in self._logs) / total

        categories: Dict[str, int] = {}
        for log in self._logs:
            cat = log.get("category")
            if cat and cat not in ("Conversation", "Welcome"):
                categories[cat] = categories.get(cat, 0) + 1

        match_rate = (matches / max(1, (matches + fallbacks))) * 100

        return AnalyticsSummary(
            total_queries=total,
            successful_matches=matches,
            fallback_queries=fallbacks,
            greeting_queries=greetings,
            match_rate_pct=round(match_rate, 2),
            average_confidence=round(avg_conf, 2),
            average_latency_ms=round(avg_latency, 2),
            top_categories=dict(sorted(categories.items(), key=lambda x: x[1], reverse=True)),
            recent_activity_count=min(10, total)
        )


# ==================================================================================================
# 8. HIGH-LEVEL UNIFIED BACKEND SERVICE (Facade Pattern)
# ==================================================================================================

class ChatbotBackendService:
    """
    Main Service Facade providing a unified API for the Frontend (Streamlit / REST API).
    """

    def __init__(self, custom_kb: Optional[List[Dict[str, Any]]] = None):
        self.repository = KnowledgeRepository(custom_kb)
        self.nlp_engine = NLPQAEngine(self.repository)
        self.session_manager = SessionManager()
        self.analytics = AnalyticsEngine()
        logger.info("ChatbotBackendService initialized successfully.")

    def process_query(self, user_query: str, session_id: str = "default_session") -> QueryResponse:
        """Processes a natural language query and records analytics."""
        response = self.nlp_engine.search(user_query)
        response.session_id = session_id

        # Record into analytics
        self.analytics.record_query(user_query, response, session_id)

        # Update session history
        self.session_manager.append_message(
            session_id=session_id,
            message=ChatMessage(role="user", content=user_query)
        )
        self.session_manager.append_message(
            session_id=session_id,
            message=ChatMessage(
                role="assistant",
                content=response.answer,
                code=response.code_example,
                confidence=response.confidence,
                category=response.category
            )
        )
        return response

    def get_categories(self) -> List[str]:
        return self.repository.get_categories()

    def get_knowledge_items(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        items = self.repository.filter_by_category(category or "All Topics")
        return [item.to_dict() for item in items]

    def get_session_history(self, session_id: str = "default_session") -> List[ChatMessage]:
        return self.session_manager.get_history(session_id)

    def clear_session(self, session_id: str = "default_session") -> None:
        self.session_manager.clear_history(session_id)

    def get_analytics(self) -> Dict[str, Any]:
        return asdict(self.analytics.get_summary())

    def health_check(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "knowledge_base_size": self.repository.count(),
            "categories_count": len(self.repository.get_categories()),
            "nlp_vocab_size": len(self.nlp_engine.idf),
            "timestamp": time.time()
        }


# Singleton instance accessor for easy import across modules
_service_instance: Optional[ChatbotBackendService] = None

def get_backend_service() -> ChatbotBackendService:
    """Returns singleton instance of the ChatbotBackendService."""
    global _service_instance
    if _service_instance is None:
        _service_instance = ChatbotBackendService()
    return _service_instance


# ==================================================================================================
# 9. OPTIONAL REST API INTEGRATION (FastAPI)
# ==================================================================================================

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    api_app = FastAPI(
        title="Python QA Chatbot API",
        description="RESTful Backend Service for Python QA Knowledge Retrieval",
        version="1.0.0"
    )

    class QueryDTO(BaseModel):
        query: str
        session_id: str = "default_session"

    @api_app.get("/api/health")
    def api_health():
        return get_backend_service().health_check()

    @api_app.post("/api/chat")
    def api_chat(payload: QueryDTO):
        service = get_backend_service()
        response = service.process_query(payload.query, payload.session_id)
        return response.to_dict()

    @api_app.get("/api/categories")
    def api_categories():
        return {"categories": get_backend_service().get_categories()}

    @api_app.get("/api/knowledge")
    def api_knowledge(category: Optional[str] = None):
        return {"items": get_backend_service().get_knowledge_items(category)}

    @api_app.get("/api/analytics")
    def api_analytics():
        return get_backend_service().get_analytics()

except ImportError:
    api_app = None  # FastAPI is optional; pure Python backend works out-of-the-box


# ==================================================================================================
# 10. CLI INTERACTIVE RUNNER & SELF-TEST SUITE
# ==================================================================================================

def run_self_tests():
    """Runs automated verification tests on NLP retrieval and latency."""
    print("=" * 70)
    print("[*] RUNNING BACKEND UNIT & RETRIEVAL VERIFICATION TESTS")
    print("=" * 70)

    service = ChatbotBackendService()
    test_cases = [
        ("What is the difference between a list and a tuple?", "match", "Data Structures"),
        ("how do decorators work", "match", "Advanced Python"),
        ("what is python gil", "match", "Advanced Python"),
        ("explain *args and **kwargs", "match", "Functions & Scope"),
        ("what is async await in python", "match", "Concurrency & Async"),
        ("memory management and garbage collection", "match", "Memory & Performance"),
        ("hi", "greeting", "Conversation"),
        ("what is random non-existent topic xyz123?", "fallback", None),
    ]

    passed = 0
    for query, expected_type, expected_cat in test_cases:
        res = service.process_query(query)
        type_ok = (res.type == expected_type)
        cat_ok = (expected_cat is None) or (res.category == expected_cat)
        status = "[PASS]" if (type_ok and cat_ok) else "[FAIL]"
        if type_ok and cat_ok:
            passed += 1
        print(f"{status} Query: '{query}' -> Type: {res.type} | Conf: {res.confidence} | Latency: {res.response_time_ms}ms")

    print("=" * 70)
    print(f"Test Summary: {passed}/{len(test_cases)} Passed | Health: {service.health_check()}")
    print("=" * 70)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_self_tests()
    else:
        run_self_tests()
        print("\n[*] Starting Interactive CLI Chat (type 'exit' to quit):")
        service = get_backend_service()
        while True:
            try:
                user_in = input("\nYou: ").strip()
                if user_in.lower() in ("exit", "quit", "q"):
                    break
                if not user_in:
                    continue
                resp = service.process_query(user_in)
                print(f"\n[Assistant] ({resp.category} | Conf: {int(resp.confidence * 100)}% | {resp.response_time_ms}ms):")
                print(resp.answer)
                if resp.code_example:
                    print("\n[Code Example]:")
                    print(resp.code_example)
            except (KeyboardInterrupt, EOFError):
                break
