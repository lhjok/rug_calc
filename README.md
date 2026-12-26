# 🧮 Rug-Calc

A zero-copy, high-performance evaluator for arbitrary-precision scientific computing. Powered by Rug, 
it delivers extreme accuracy and numerical stability with minimal memory overhead.

## ✨ Features

* 🚀 **High Performance**: Features a **non-recursive** architecture that evaluates expressions in a **single traversal**, ensuring predictable and blazing-fast execution.
* ⚖️ **User-Defined Precision**: Empowering users to specify custom **internal bit-depths**, transcending the limitations of standard hardware floats for mission-critical and research-grade calculations.
* 📦 **Zero-Copy & Efficient**: Utilizes **byte-level scanning** and a custom **state-machine** to minimize memory allocations and CPU overhead during expression parsing.
* 🧪 **Rich Mathematical Suite**: Supports **Supports over 60 built-in functions**, including advanced Trigonometry, Gamma, Zeta, Airy, and Error functions.
* 🔭 **Scientific Constants**: Instant, high-precision access to fundamental constants: Pi (**P**), Euler-Mascheroni (**Y**), Catalan (**G**), Euler's number (**E**), and Log2 (**L**).
* 🎨 **Smart Formatting**: Provides versatile output options, including **fixed-point rounding** and **"clean" string formatting** with support for up to 10000 decimal places.
* 🪆 **Non-Recursive Arbitrary Nesting**: Fully supports arbitrarily deep nesting of parentheses, functions, and **multi-parameter** combinations, handles all valid mathematical nested structures, and fundamentally eliminates the hidden hazard of call stack overflows.
* 🔧 **Custom Variables & Functions**: Supports user-defined variables and functions through both Rust APIs and mathematical expressions, with explicit definition and replacement operations.
* 🔀 **Conditional Expressions**: Supports the C-style ternary operator (`cond ? true_expr : false_expr`) and the functional form `if(cond, true_expr, false_expr)`. Both forms support arbitrary nesting.
* 🛡️ **Robust Stability**: Designed for applications requiring **extreme numerical stability** and graceful error handling over panics.

## 🚀 Quick Start
Add this to your `Cargo.toml`:

```toml
[dependencies]
rug_calc = "2.1.1"
```

## 🛠️ Supported Syntax
`rug_calc` utilizes a state-machine parser to handle complex mathematical structures without recursion:
* Basic arithmetic operations: `+`, `-`, `*`, `/`, `%`, `^`
* Floating-point remainder (fmod): `%`
* Exponentiation (power): `^`
* Postfix factorial operator applied to non-negative integers: `!`
* Arbitrarily deep nesting of grouped expressions: `()`
* Scientific notation: `1.23e-5`, `1.23e+5`, `1.23e5`
* Constant Identifiers: `P`, `Y`, `G`, `L`, `E`
* Operator Distinction: Automatically distinguishes between unary negation and binary subtraction based on context. `0-5` vs. `-5`
* Supports scientific notation: `e` is supported when preceded by a digit.
* Supports permissive implicit multiplication (default: implicit multiplication takes higher precedence than explicit multiplication)
* Conditional (ternary) operator: `cond ? true_expr : false_expr`
* Conditional function: `if(cond, true_expr, false_expr)`
* Both forms support arbitrary nesting

## 📚 Mathematical Function Support
`rug_calc` provides a comprehensive suite of arbitrary-precision functions powered by the MPFR library.
* Advanced functions (Single-parameter): `ai`, `abs`, `cos`, `sin`, `tan`, `csc`, `sec`, `cot`, `coth`, `ceil`, `cosh`, `sinh`, `tanh`, `sech`, `ln`, `csch`, `acos`, `asin`, `atan`, `acosh`, `asinh`, `atanh`, `log2`, `log10`, `sqrt`, `cbrt`, `fac`, `erf`, `li2`, `exp`, `exp2`, `exp10`, `eint`, `zeta`, `trunc`, `gamma`, `floor`, `fract`, `signum`, `erfc`, `digamma`, `recip`, `ln_gamma`, `j0`, `j1`, `y0`, `y1`, `square`
* Advanced functions (Two-parameter): `root`, `max`, `min`, `sinu`, `atan2`, `hypot`, `tanu`, `gamma_inc`, `positive_diff`, `remainder`, `rooti`, `agm`, `pow`, `jn`, `yn`, `copysign`

## 💎 Constant Identifiers
To maintain parsing efficiency and avoid ambiguity with functions, constants use single-character uppercase identifiers:
* `P`: Pi constant
* `Y`: Euler-Mascheroni constant
* `G`: Catalan’s constant
* `L`: Natural logarithm of 2 `Log2`
* `E`: Euler's number `exp(1)`

## 🧩 Custom Variables

`rug_calc` supports user-defined variables in two ways: direct value assignment using Rust methods and expression-based definitions using the built-in parser.

Custom variables support both immutable definitions and mutable replacements. Variables can also reference other custom variables and mathematical expressions.

### 1. Direct Value Assignment

You can create custom variables directly from `rug::Float` values using `set_variable()` or `replace_variable()`.

- `set_variable()`: Defines a new variable only if the name does not already exist.
- `replace_variable()`: Inserts or overwrites an existing variable and returns the previous entry, if any.

```rust
use rug::Float;
use rug_calc::Calculator;

let mut calc = Calculator::new(2560);

// Create an immutable variable.
let val = Float::with_val(2560, 5.0);
calc.set_variable("a", val).unwrap();

// Use the custom variable in an expression.
let result = calc.eval("a*2").unwrap();

// Replace the existing variable.
let new_val = Float::with_val(2560, 10.0);
calc.replace_variable("a", new_val);

// The updated value is used in subsequent calculations.
let result = calc.eval("a*2").unwrap();
```

### 2. Expression-Based Definitions

Custom variables can also be created directly from mathematical expressions using `set_variable_expr()` and `replace_variable_expr()`.

- `set_variable_expr()`: Defines a new variable from an expression if the name does not already exist.
- `replace_variable_expr()`: Inserts or replaces a variable using an expression.

You can also define or replace variables directly inside an expression:

- `@name=expression`: Defines a new variable. An error is returned if the name already exists.
- `$name=expression`: Replaces an existing variable.

```rust
use rug_calc::Calculator;

let mut calc = Calculator::new(2560);

// Define variables using expressions.
let a = calc.set_variable_expr("a", "5").unwrap();
let b = calc.set_variable_expr("b", "a+5").unwrap();

// Define another variable using the expression parser.
let c = calc.eval("@c=a+b").unwrap();

// Replace an existing variable.
let updated = calc.eval("$a=10").unwrap();

// Variables can reference other custom variables.
let result = calc.eval("a+b+c").unwrap();
```

### 3. Variable Management

The calculator provides methods to inspect and manage custom variables:

```rust
// Check whether a variable exists.
let exists = calc.has_variable("a");

// Retrieve a variable entry.
let variable = calc.get_variable("a");

// Remove a variable.
let removed = calc.remove_variable("a");

// Remove all custom variables.
calc.clear_variables();
```

`get_variable()` returns a reference to a `VarEntry`, which can contain either a direct `Float` value or an expression.

---

## 🧩 Custom Functions

`rug_calc` supports user-defined mathematical functions through both Rust methods and expression-based definitions.

Custom functions support multiple parameters and can reference other custom functions, variables, and built-in mathematical functions.

### 1. Method-Based Definitions

You can define custom functions directly through Rust methods using `define_function()` and `replace_function()`.

Both methods accept four arguments:

- `name`: The custom function name.
- `params`: A list of parameter names.
- `args`: Sample argument values used to validate the function.
- `expr`: The mathematical expression that defines the function.

The number of parameters must match the number of sample arguments.

- `define_function()`: Defines a new function only if the name does not already exist.
- `replace_function()`: Inserts or overwrites an existing function.

```rust
use rug_calc::Calculator;

let mut calc = Calculator::new(2560);

// Define a single-parameter function.
calc.define_function("f", &["x"], &[3.0], "x+5").unwrap();

// Define a multi-parameter function.
calc.define_function("g", &["x", "y", "z"], 
    &[2.0, 3.0, 5.0], "x^2+y^3+z^5").unwrap();

// Call custom functions in expressions.
let result1 = calc.eval("f(3)").unwrap();
let result2 = calc.eval("g(2,3,5)").unwrap();

// Replace an existing function.
calc.replace_function("f", &["x"], &[3.0], "x*10").unwrap();

// The updated function is used in subsequent calculations.
let result3 = calc.eval("f(3)").unwrap();
```

### 2. Expression-Based Definitions

Custom functions can also be defined directly through the expression parser.

The syntax is similar to variable definitions:

- `@f(x)=expression`: Defines a new custom function.
- `$f(x)=expression`: Replaces an existing custom function.

Multiple parameters are separated by commas.

The `|` character can be used to separate a function definition from an expression that calls the newly defined function.

```rust
use rug_calc::Calculator;

let mut calc = Calculator::new(2560);

// Define a single-parameter function and evaluate it.
let result1 = calc.eval("@f(x)=x+5|f(3)").unwrap();

// Define a two-parameter function.
let result2 = calc.eval("@g(x,y)=x^2+y^2|g(2,3)").unwrap();

// Replace an existing function.
let result3 = calc.eval("$f(x)=x*10|f(3)").unwrap();

// Custom functions can call other custom functions.
let custom = calc.eval("@h(x)=f(x)+g(x,2)|h(3)").unwrap();
let result4 = calc.eval("h(3)").unwrap();
```

### 3. Function Management

The calculator also provides methods to inspect and manage custom functions:

```rust
// Check whether a function exists.
let exists = calc.has_function("f");

// Retrieve a function entry.
let function = calc.get_function("f");

// Remove a function.
let removed = calc.remove_function("f");

// Remove all custom functions.
calc.clear_functions();
```

`get_function()` returns a reference to a `FuncEntry`, containing the function's parameter names and expression.

### 4. Important Notes

- Custom variable and function names must be unique when using immutable definition methods or the `@` syntax.
- Use replacement methods or the `$` syntax to update existing definitions.
- Expression-based variables and functions are evaluated by the calculator's parser.
- Custom functions require sample arguments when defined through Rust methods. These arguments are used to validate the function expression.
- The number of sample arguments must match the number of declared parameters.
- Custom definitions are stored in the calculator instance and can be reused in subsequent expressions.

## 🔀 Conditional Expressions
`rug_calc` supports conditional evaluation in two equivalent forms. Both support arbitrary nesting and can be mixed freely.

### Ternary Operator
* Only the selected branch is evaluated (short-circuit style semantics for the chosen path).
* Nesting is fully supported.

```rust
// Create calculator instance
let mut calc = Calculator::new(2560);
calc.set_filter(true);  // Enable whitespace filtering

// Basic usage
let cond1 = calc.eval("5>3?10:20").unwrap();

// Nested ternary
let cond2 = calc.eval("6>5?(5>6?8:7):3").unwrap();
```

### IF Function
* This is functionally equivalent to the ternary operator and is often more readable for nested conditions.

```rust
// Create calculator instance
let mut calc = Calculator::new(2560);
calc.set_filter(true);  // Enable whitespace filtering

// Basic usage
let cond1 = calc.eval("if(5>3,10,20)").unwrap();

// Nested if
let cond2 = calc.eval("if(6>5,if(5>6,8,7),3)").unwrap();

// Mixing ternary and if
let cond3 = calc.eval("if(6>5,5>6?8:7,3)").unwrap();
```

## 🧠 Intelligent Sign Recognition
One of the core strengths of `rug_calc` is its ability to distinguish between a Unary Minus (negative) and a Binary Minus (subtraction) in a single pass.
* Smart Context Detection: The state machine automatically identifies whether a minus sign is a unary sign prefix (e.g., `-5`) or an operator (e.g., `10-5`) based on the preceding Marker.
* Scientific Notation Integration: It seamlessly recognizes signs within exponents (e.g., `-1e-10`) without breaking the mathematical flow.

## 💡 Example Usage
The following example demonstrates how to use the calculator.

```rust
use rug_calc::Calculator;

// Create a calculator instance with 2560-bit precision.
let mut calc = Calculator::new(2560);
calc.set_filter(true);  // Enable whitespace filtering

// 1. Simple arithmetic with negative results
let result = calc.eval("8*(6+6/2-2*5)+-2").unwrap();

// 2. Scientific Notation (Zero-Copy parsing of 'e')
// Calculates: (1.23*10^-5)*2
let sci_result = calc.eval("1.23e-5*2").unwrap();
println!("Scientific result: {}", sci_result);

// 3.1 Advanced functions (Single-parameter)
let cos_sin_pi_4 = calc.eval("cos(sin(P/4))").unwrap();
// 3.2 Advanced functions (Two-parameter)
let atan2 = calc.eval("atan2(3.0, -4.0)").unwrap();

// 4. Mixing Scientific Notation with Special Constants
// Calculates: 5.0*10^12 divided by Euler-Mascheroni constant
let mixed_result = calc.eval("5.0e+12/Y").unwrap();

// 5. Deeply Nested Mathematical Expressions
let expr = "8*6-(cos(6-3*(6/P^2-6)*3)+5)/Y*8";
let complex = calc.eval(expr).unwrap();

// 6. High-precision string output (50 decimal places)
let pi_str = calc.eval_round("P", Some(50)).unwrap();
println!("Pi to 50 places: {}", pi_str);

// 7. Small number formatting from scientific notation
let small_val = calc.eval_round("1e-10", Some(12)).unwrap();
println!("Small value: {}", small_val); // "0.0000000001"
```

## Contributing
Contributions are welcome! Please open issues or pull requests on [GitHub](https://github.com/lhjok/rug_calc).

## License
This project is licensed under the MIT License.