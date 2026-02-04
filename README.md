# Linear Programming Solver (GUI-Based)

A Python-based desktop application for defining, visualizing, and solving **Linear Programming (LP) problems** using multiple optimization techniques.  
The application provides an interactive **Tkinter GUI** that allows users to build models, select solution methods, and view results easily.

---

## 📌 Features

- User-friendly **Graphical Interface (GUI)**
- Supports dynamic number of:
  - Decision variables
  - Constraints
- Real-time objective function preview
- Scrollable input fields
- Multiple solving methods
- Visual output for graphical solutions
- Detailed result reporting

---

## ⚙️ Implemented Solution Methods

This project implements the following optimization techniques:

### 1️⃣ Graphical Method
- For problems with **two variables only**
- Plots constraints and feasible region
- Displays optimal point visually using Matplotlib

### 2️⃣ Simplex Method
- Standard simplex algorithm
- Supports slack variables
- Detects:
  - Optimal solutions
  - Unbounded cases
  - Multiple optimal solutions

### 3️⃣ Big-M Method
- Handles `<=`, `>=`, and `=` constraints
- Introduces artificial variables
- Detects infeasible and unbounded solutions
- Displays final simplex tableau

### 4️⃣ Constrained Lagrange Multipliers
- Solves constrained optimization problems
- Uses symbolic computation (SymPy)
- Handles equality and inequality constraints
- Finds stationary points under constraints

### 5️⃣ Unconstrained Lagrange Optimization
- Solves optimization problems without constraints
- Uses gradient and Hessian matrix
- Determines local maxima

---

## 🛠️ Technologies Used

- **Python 3**
- **Tkinter** → GUI development
- **NumPy** → Numerical operations
- **Matplotlib** → Graph plotting
- **SymPy** → Symbolic mathematics
-----
