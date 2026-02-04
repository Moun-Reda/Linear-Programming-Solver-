# GUI_OR.py
# A GUI application for defining and solving Linear Programming problems.
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as pl
import numpy as np
import sympy as sp

# Utility functions

def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def format_solution(sol_dict):
    parts = []
    for k, v in sol_dict.items():
        parts.append(f"{k} = {v:.6g}")
    return ", ".join(parts)


# GUI Application class

class LPGuiApp(tk.Tk):
    def __init__(self):
        super().__init__()
        # 
        self.style = ttk.Style()
        self.style.configure("Objective.TLabelframe", background="#ECF0F1", borderwidth=2, relief="ridge")
        self.style.configure("Constraints.TLabelframe", background="#FDFEFE", borderwidth=2, relief="ridge")
        self.style.configure("Solver.TLabelframe", background="#ECF0F1", borderwidth=2, relief="ridge")
        # 
        self.title("LP Solver - Final Project GUI")
        self.geometry("980x700")
        self.minsize(900,600)

        # Page header
        header = tk.Label(self, text="Factory Production Problem",
                  font=("Helvetica", 18, "bold"),
                  bg="#34495E", fg="white",
                  pady=12)
        header.pack(fill='x', padx=0, pady=(6,8))


        # Data holders
        self.var_entries = []           # objective entries
        self.constraint_rows = []       # list of dicts {entries:list, relation:Combobox, rhs:Entry}
        self.n_vars = 0
        self.n_cons = 0

        # Build UI
        self._build_controls()
        self._build_objective_panel()
        self._build_constraints_panel()
        self._build_method_panel()
        self._build_results_panel()



        # initialize — ensure GUI IntVars reflect the defaults and create fields accordingly
        self.nvar_var.set(self.n_vars)
        self.ncons_var.set(self.n_cons)
        self.create_variable_fields(self.n_vars)
        self.create_constraint_fields(self.n_cons)


    # UI construction 
    def _build_controls(self):
        top = tk.Frame(self)
        top.pack(fill='x', padx=8, pady=6)

        tk.Label(top, text="Number of products (n):").pack(side='left')
        self.nvar_var = tk.IntVar(value=0)
        nvar_entry = tk.Entry(top, textvariable=self.nvar_var, width=6)
        nvar_entry.pack(side='left', padx=6)
        tk.Button(top, text="Create Variables", command=self.on_create_vars,
          bg="#BC167C", fg="white",
          font=("Helvetica", 10, "bold"),
          activebackground="#1B1318", activeforeground="white",
          relief="raised", bd=3).pack(side='left', padx=6)

        tk.Label(top, text="  Resource constraints (m):").pack(side='left', padx=(12,0))
        self.ncons_var = tk.IntVar(value=0)
        ncons_entry = tk.Entry(top, textvariable=self.ncons_var, width=6)
        ncons_entry.pack(side='left', padx=6)
        tk.Button(top, text="Create Constraints", command=self.on_create_cons,bg="#BC167C", fg="white",
          font=("Helvetica", 10, "bold"),
          activebackground="#1B1318", activeforeground="white",
          relief="raised", bd=3).pack(side='left', padx=6)

        tk.Button(top, text="Clear All", command=self.on_clear_all, bg="#BC167C", fg="white",
          font=("Helvetica", 10, "bold"),
          activebackground="#1B1318", activeforeground="white",
          relief="raised", bd=3).pack(side='right', padx=8)

    def _build_objective_panel(self):
        frame = ttk.LabelFrame(self, text="Objective Function (coefficients per variable)", style="Objective.TLabelframe", padding=10)

        frame.pack(fill='x', padx=8, pady=6)

        # Maximum
        tk.Label(frame, text="Maximum available amount of each resource",
                font=("Arial", 10, "italic")).pack(anchor='w', padx=8, pady=(6,0))

        # --- Scrollable Objective Function (Horizontal) ---
        canvas = tk.Canvas(frame, height=40)
        canvas.pack(side='top', fill='x', expand=True, padx=6, pady=6)

        h_scroll = ttk.Scrollbar(frame, orient='horizontal', command=canvas.xview)
        h_scroll.pack(side='bottom', fill='x')

        self.vars_frame = tk.Frame(canvas)
        # this will keep the canvas scrollregion updated when vars_frame size changes
        self.vars_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        canvas.create_window((0,0), window=self.vars_frame, anchor='nw')
        canvas.configure(xscrollcommand=h_scroll.set)

        # Objective preview label
        self.preview_label = tk.Label(frame, text="Objective Function: ",
                              anchor='w', justify='left',
                              font=("Helvetica", 10, "bold"),
                              bg="#ECF0F1", fg="#34495E",
                              wraplength=900)
        self.preview_label.pack(fill='x', padx=8, pady=(0,6))


    def _build_constraints_panel(self):
        frame = ttk.LabelFrame(self, text="Constraints", style="Constraints.TLabelframe", padding=10)

        frame.pack(fill='x', expand=False, padx=8, pady=(4,6))  

        # constraints
        frame.config(height=200)
        frame.pack_propagate(False)

        # canvas for scrollable constraint rows
        canvas = tk.Canvas(frame, height=200)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar = ttk.Scrollbar(frame, orient='vertical', command=canvas.yview)
        scrollbar.pack(side='right', fill='y')
        self.cons_container = tk.Frame(canvas)
        self.cons_container.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0), window=self.cons_container, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)


    def _build_method_panel(self):
            frame = ttk.LabelFrame(self, text="Solver & Actions", style="Solver.TLabelframe", padding=8)

            frame.pack(fill='x', padx=8, pady=6)

            tk.Label(frame, text="Method:").pack(side='left', padx=8)
            self.method_var = tk.StringVar(value=" ")
            # keep a reference to the combobox so we can update its values later
            self.method_cb = ttk.Combobox(frame, textvariable=self.method_var,
                              values=["Graphical", "Simplex", "Big-M", "Constrained Lagrange", "Unconstrained Lagrange"],
                              width=16, font=("Helvetica", 10, "bold"), state="readonly")
            self.method_cb.pack(side='left', padx=8)

            tk.Button(frame, text="Solve", command=self.on_solve, bg="#4CAF50", fg="white").pack(side='right', padx=8)
            tk.Button(frame, text="Preview Model", command=self.on_preview_model).pack(side='right')

            # ensure options reflect current variable count at startup
            self._update_method_options()



    def _build_results_panel(self):
        frame = ttk.LabelFrame(self, text="Results")
        frame.pack(fill='both', expand=True, padx=8, pady=6)

        self.results_text = scrolledtext.ScrolledText(frame, height=25, wrap='word',
                                              font=('Consolas',10),
                                              bg="#FDFEFE", fg="#2C3E50",
                                              bd=3, relief="sunken")

        self.results_text.pack(fill='both', expand=True, padx=6, pady=6)


    # Dynamic fields creation
    def create_variable_fields(self, n):
        # preserve old values
        old_vals = [e.get() for e in self.var_entries] if self.var_entries else []
        # clear
        for w in self.vars_frame.winfo_children():
            w.destroy()
        self.var_entries = []
        # create
        for i in range(n):
            lbl = tk.Label(self.vars_frame, text=f"x{i+1} coef:")
            lbl.grid(row=0, column=2*i, sticky='e', padx=2, pady=4)
            ent = tk.Entry(self.vars_frame, width=8, font=("Helvetica",10), bd=2, relief="groove")
            ent.grid(row=0, column=2*i+1, padx=(2,8), pady=4)
            if i < len(old_vals) and old_vals[i] != "":
                ent.insert(0, old_vals[i])
            else:
                ent.insert(0, "0")
            # update preview immediately when user types
            ent.bind("<KeyRelease>", lambda event, idx=i: self.update_preview())
            self.var_entries.append(ent)
        self.update_preview()

    def create_constraint_fields(self, m):
        # preserve old values
        old_data = []
        for row in self.constraint_rows:
            vals = [e.get() for e in row['entries']]
            old_data.append((vals, row['relation'].get(), row['rhs'].get()))

        # clear
        for w in self.cons_container.winfo_children():
            w.destroy()
        self.constraint_rows = []

        for r in range(m):
            row_frame = tk.Frame(self.cons_container)
            row_frame.pack(fill='x', pady=2, padx=6)
            entries = []
            for i in range(self.n_vars):
                lbl = tk.Label(row_frame, text=f"x{i+1}")
                lbl.grid(row=0, column=3*i, padx=(0,2))
                ent = tk.Entry(row_frame, width=7)
                ent.grid(row=0, column=3*i+1, padx=(0,6))
                entries.append(ent)
            rel_var = tk.StringVar(value="<=")
            rel_cb = ttk.Combobox(row_frame, textvariable=rel_var, values=["<=", ">=", "="], width=4)
            rel_cb.grid(row=0, column=3*self.n_vars, padx=(6,6))
            rhs_ent = tk.Entry(row_frame, width=8)
            rhs_ent.grid(row=0, column=3*self.n_vars+1, padx=(0,6))
            # restore if possible
            if r < len(old_data):
                vals, rel_old, rhs_old = old_data[r]
                for i, v in enumerate(vals):
                    if i < len(entries) and v != "":
                        entries[i].insert(0, v)
                # set relation and RHS once (outside the loop)
                rel_var.set(rel_old)
                rhs_ent.insert(0, rhs_old if rhs_old != "" else "0")
            else:
                for ent in entries:
                    ent.insert(0, "0")
                # initialize RHS for newly created row
                rhs_ent.insert(0, "0")

            self.constraint_rows.append({'entries': entries, 'relation': rel_cb, 'rhs': rhs_ent})

    def _update_method_options(self):
        # base solvers always available
        vals = ["Simplex", "Big-M"]

        # Graphical only when variables <= 2
        if self.n_vars <= 2:
            vals.insert(0, "Graphical") # Graphical only when <= 2

        # Lagrange: pick constrained vs unconstrained depending on number of constraints
        if self.n_cons == 0:
            vals.append("Unconstrained Lagrange")
        else:
            vals.append("Constrained Lagrange") # constrained when constraints exist

        # update combobox values (if combobox exists)
        try:
            self.method_cb['values'] = vals
        except Exception:
            return

        # if currently selected method is no longer valid, reset to the first option
        current = self.method_var.get()
        if current not in vals:
            # pick sensible default (keep Graphical if present, else first in vals)
            default = vals[0] if vals else ""
            self.method_var.set(default)



    # Button handlers
    def on_create_vars(self):
        try:
            n = int(self.nvar_var.get())
            if n < 1:
                raise ValueError
        except Exception:
            messagebox.showerror("Invalid", "Please enter a positive integer for number of variables.")
            return
        self.n_vars = n
        self.create_variable_fields(n)
        # re-create constraints to match new variable count (preserve values)
        self.create_constraint_fields(len(self.constraint_rows) if self.constraint_rows else self.n_cons)
        # ensure preview updates after creating fields
        self.update_preview()

        # update solver method options because number of variables changed
        self._update_method_options()

    def on_create_cons(self):
        try:
            m = int(self.ncons_var.get())
            if m < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Invalid", "Please enter a non-negative integer for number of constraints.")
            return
        self.n_cons = m
        self.create_constraint_fields(m)
        self.update_preview() # ensure preview updates (in case UI depends on constraints or user changed vars earlier)

        # update solver method options because number of constraints changed
        self._update_method_options()


    def on_clear_all(self):
        if messagebox.askyesno("Clear All", "Clear all fields and reset to defaults?"):
            self.n_vars = 0
            self.n_cons = 0
            self.nvar_var.set(self.n_vars)
            self.ncons_var.set(self.n_cons)
            self.create_variable_fields(self.n_vars)
            self.create_constraint_fields(self.n_cons)
            self.results_text.delete('1.0', tk.END)

            # update solver method options after clearing
            self._update_method_options()


    def collect_model(self):
        # Read objective coefficients
        coefs = []
        for e in self.var_entries:
            txt = e.get().strip()
            if txt == "":
                txt = "0"
            try:
                val = float(txt)
            except Exception:
                raise ValueError("Objective coefficients must be numeric.")
            coefs.append(val)
        opt = "Max"

        # Read constraints
        A = []
        b = []
        relations = []
        for idx, row in enumerate(self.constraint_rows):
            row_coefs = []
            for e in row['entries']:
                txt = e.get().strip()
                if txt == "":
                    txt = "0"
                try:
                    v = float(txt)
                except Exception:
                    raise ValueError(f"Constraint {idx+1} coefficients must be numeric.")
                row_coefs.append(v)
            rhs_txt = row['rhs'].get().strip()
            if rhs_txt == "":
                rhs_txt = "0"
            try:
                rhsv = float(rhs_txt)
            except Exception:
                raise ValueError(f"Constraint {idx+1} RHS must be numeric.")
            rel = row['relation'].get().strip()
            if rel not in ("<=", ">=", "="):
                raise ValueError(f"Constraint {idx+1} relation must be one of <=, >=, =.")
            A.append(row_coefs)
            b.append(rhsv)
            relations.append(rel)
        return opt, coefs, A, b, relations

    def on_preview_model(self):
        try:
            opt, coefs, A, b, relations = self.collect_model()
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return
        # show preview text
        obj_s = f"{opt} Z = " + " + ".join([f"{coefs[i]}x{i+1}" for i in range(len(coefs))])
        cons_lines = []
        for row_coefs, rel, rhs in zip(A, relations, b):
            cons_lines.append(" + ".join([f"{row_coefs[i]}x{i+1}" for i in range(len(row_coefs))]) + f" {rel} {rhs}")
        txt = "Model Preview:\n"
        txt += obj_s + "\n\nConstraints:\n" + "\n".join(cons_lines)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert(tk.END, txt)

        # Solve handler
    def on_solve(self):
        self.results_text.delete('1.0', tk.END)
        try:
            opt, c_coefs, A, b, relations = self.collect_model()
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return

        n = len(c_coefs)
        method = self.method_var.get()

        # Prepare data for linprog style if possible
        # We'll build A_ub/b_ub and A_eq/b_eq appropriately.
        A_ub = []
        b_ub = []
        A_eq = []
        b_eq = []
        for row, rel, rhs in zip(A, relations, b):
            if rel == "<=":
                A_ub.append(row); b_ub.append(rhs)
            elif rel == ">=":
                # convert to -row <= -rhs
                A_ub.append([-v for v in row]); b_ub.append(-rhs)
            else:  # "="
                A_eq.append(row); b_eq.append(rhs)

        bounds = [(0, None) for _ in range(n)]  # assume non-negativity
        
        # Call appropriate method
        if method == "Graphical":
            # ensure exactly 2 variables
            if n != 2:
                messagebox.showerror("Graphical Error", "Graphical method requires exactly 2 variables.")
                return

            # build constraints for graphical()
            constraints = []
            for row, rel, rhs in zip(A, relations, b):
                # ensure row has exactly 2 coeffs (or pad with zeros)
                r = list(row)[:2] + [0]*max(0, 2 - len(row))
                constraints.append((tuple(r[:2]), rhs, rel))

            obj = (c_coefs[0], c_coefs[1])  # objective coefficients (a, b) for ax + by

            # call graphical (this will show the plot window)
            gres = graphical(obj, constraints)

            # Prepare textual output
            lines = ["Graphical Method Result:"]
            if isinstance(gres, str):
                # graphical returned an error message string like "No feasible region found."
                lines.append(gres)
            elif gres is None:
                lines.append("No result returned from graphical().")
            else:
                try:
                    # assume gres is list/iterable of points (numpy arrays or sequences)
                    opt_pts = [np.asarray(p, dtype=float) for p in gres]
                    if not opt_pts:
                        lines.append("No optimal point found.")
                    else:
                        z_a, z_b = obj
                        # show all optimal points and Z
                        zvals = [z_a*p[0] + z_b*p[1] for p in opt_pts]
                        for i, (p, z) in enumerate(zip(opt_pts, zvals), start=1):
                            lines.append(f"Optimal point {i}: x={p[0]:.6g}, y={p[1]:.6g}   Z={z:.6g}")
                except Exception:
                    # fallback: stringify whatever was returned
                    lines.append("Result (raw): " + str(gres))

            # show in results text widget
            self.results_text.insert(tk.END, "\n".join(lines))

        elif method == "Simplex":
            # call simplex method
            simplex_res = simplex(A, b, c_coefs)

            # If simplex returned the older tuple-style (fallback), keep old behaviour
            if isinstance(simplex_res, tuple) and len(simplex_res) >= 3:
                status, optimal_value, solution = simplex_res
                if status.startswith("Optimal"):
                    sol_dict = {f"x{i+1}": solution[i] for i in range(len(solution))}
                    result_txt = f"Status: {status}\nOptimal Value (Z): {optimal_value:.6g}\nSolution: {format_solution(sol_dict)}"
                else:
                    result_txt = f"Status: {status}\nNo feasible solution found."
                self.results_text.insert(tk.END, result_txt)
            else:
                sr = simplex_res or {}
                solution = sr.get("solution")
                optimal_value = sr.get("optimal_value")
                basis = sr.get("basis", [])
                final_tableau = sr.get("final_tableau")
                alt_points = sr.get("alt_points", [])
                alt_solutions = sr.get("alt_solutions", [])

                lines = []
                status = "Optimal"
                if alt_solutions:
                    status = "Optimal - Multiple Solutions"
                lines.append(f"Status: {status}")

                if solution is not None:
                    sol_list = [float(x) for x in np.asarray(solution).flatten()]
                    lines.append(f"Optimal Value (Z): {float(optimal_value):.6g}" if optimal_value is not None else "Optimal Value (Z): N/A")
                    lines.append("Solution:")
                    for i, v in enumerate(sol_list, start=1):
                        lines.append(f"  x{i} = {v:.6g}")
                else:
                    lines.append("Solution: None")

                # show up to 2 alternative points (if any)
                if alt_points:
                    lines.append("\nAlternative optimal corner points (up to 2):")
                    for idx, pt in enumerate(alt_points, start=1):
                        pt_str = ", ".join(f"x{i+1}={float(val):.6g}" for i, val in enumerate(pt))
                        lines.append(f"  {idx}. {pt_str}")
                elif alt_solutions:
                    # fallback: if alt_solutions present but alt_points empty, show a summary
                    lines.append("\nAlternative solutions (brief):")
                    for s in alt_solutions[:2]:
                        vec = s.get("solution_vec")
                        pt_str = ", ".join(f"x{i+1}={float(vec[i]):.6g}" for i in range(len(vec)))
                        lines.append(f"  when entering {s.get('enter_var')} -> {pt_str}   Z={float(s.get('Z')):.6g}")

                # preview final tableau (small)
                if final_tableau is not None:
                    ft = np.asarray(final_tableau)
                    lines.append("\nFinal tableau:")
                    r_show = min(6, ft.shape[0])
                    for rr in range(r_show):
                        row_vals = " | ".join(f"{ft[rr, cc]:.6g}" for cc in range(min(12, ft.shape[1])))
                        lines.append("  " + row_vals)

                result_txt = "\n".join(lines)
                self.results_text.insert(tk.END, result_txt)



        elif method == "Big-M":
            bigm_res = big_m_method(c_coefs, A, b, relations)

            # build result text depending on returned format
            if isinstance(bigm_res, dict):
                status = bigm_res.get("status")
                Z_opt = bigm_res.get("Z")
                solution = bigm_res.get("solution")
                basic_vars = bigm_res.get("basic_vars")            # readable names
                alt_vars = bigm_res.get("alt_vars")
                alt_solutions = bigm_res.get("alt_solutions")
                var_names = bigm_res.get("var_names")
                col_names = bigm_res.get("col_names", var_names + ["RHS"])
                final_tableau = bigm_res.get("final_tableau")

                lines = []
                lines.append(f"Status: {status}")

                if status == "Optimal":
                    if solution is not None:
                        sol_list = [float(x) for x in np.asarray(solution).flatten()]
                        sol_dict = {f"x{i+1}": sol_list[i] for i in range(len(sol_list))}
                        lines.append(f"Optimal Value (Z): {float(Z_opt):.6g}")
                        lines.append("Solution:")
                        for k, v in sol_dict.items():
                            lines.append(f"  {k} = {v:.6g}")
                    else:
                        lines.append("Solution: None")

                    if basic_vars:
                        lines.append("\nBasic variables (names): " + ", ".join(map(str, basic_vars)))
                    
                    if alt_vars:
                        alt_readable = []
                        for v in alt_vars:
                            if v < len(var_names):
                                alt_readable.append(var_names[v])
                            else:
                                alt_readable.append(str(v))
                        lines.append("Alternative entering variables: " + ", ".join(alt_readable))

                    if alt_solutions:
                        lines.append("\nAlternative Solutions (brief):")
                        for var, sol in alt_solutions:
                            svals = [float(x) for x in np.asarray(sol).flatten()]
                            lines.append(f"  When {var} enters basis -> " +
                                        ", ".join(f"x{i+1}={svals[i]:.6g}" for i in range(len(svals))))

                    # preview final tableau with column headers
                    if isinstance(final_tableau, (list, tuple)):
                        ft = np.array(final_tableau)
                    else:
                        ft = np.asarray(final_tableau)

                    # limit preview size
                    r_show = min(8, ft.shape[0])
                    c_show = min(len(col_names), ft.shape[1])  # ensure header length
                    c_show = min(c_show, 12)

                    # header row
                    header_cells = [col_names[j] if j < len(col_names) else f"c{j}" for j in range(c_show)]
                    col_widths = [max(8, len(h)) for h in header_cells]
                    header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(header_cells))
                    lines.append(header_line)
                    lines.append("-" * min(160, len(header_line)))

                    for rr in range(r_show):
                        row_vals = []
                        for cc in range(c_show):
                            try:
                                v = ft[rr, cc]
                                row_vals.append(f"{v:.6g}".rjust(col_widths[cc]))
                            except Exception:
                                row_vals.append("".rjust(col_widths[cc]))
                        lines.append(" | ".join(row_vals))

                elif status == "Unbounded":
                    lines.append("Unbounded - objective can increase without bound.")
                    if final_tableau is not None:
                        lines.append(f"Final tableau shape: {np.asarray(final_tableau).shape}")
                elif status == "Infeasible":
                    lines.append("Infeasible - no feasible solution.")
                    if final_tableau is not None:
                        lines.append(f"Final tableau shape: {np.asarray(final_tableau).shape}")
                else:
                    lines.append("Big-M returned unexpected status.")
                    lines.append(str(bigm_res))

                result_txt = "\n".join(lines)


            else:
                # fallback: if big_m_method returned old-style tuple
                            try:
                                status, Z_opt, solution = bigm_res
                            except Exception:
                                result_txt = f"Big-M returned unknown format: {bigm_res}"
                            else:
                                if status == "Optimal":
                                    sol_list = [float(x) for x in np.asarray(solution).flatten()]
                                    sol_dict = {f"x{i+1}": sol_list[i] for i in range(len(sol_list))}
                                    result_txt = (f"Status: {status}\n"
                                                f"Optimal Value (Z): {Z_opt:.6g}\n"
                                                f"Solution: {format_solution(sol_dict)}")
                                else:
                                    result_txt = f"Status: {status}\nNo feasible solution found."

            # finally show in GUI
            self.results_text.delete('1.0', tk.END)
            self.results_text.insert(tk.END, result_txt)


        elif method == "Constrained Lagrange":
            # call constrained lagrange
            lagrange_res = lagrange(
                " + ".join([f"{c_coefs[i]}*x{i+1}" for i in range(len(c_coefs))]),
                [ (A[i], b[i], relations[i]) for i in range(len(A)) ],
                [f"x{i+1}" for i in range(len(c_coefs))]
            )

            # Format output robustly
            if lagrange_res is None:
                result_txt = "No feasible solution found."
            else:
                # expected return: (point_dict, objective_value)
                try:
                    point, val = lagrange_res
                except Exception:
                    # If function returned something else, just stringify it
                    result_txt = "Result:\n" + str(lagrange_res)
                else:
                    # convert sympy objects to plain python floats/strings where possible
                    def _fmt_val(v):
                        try:
                            return float(v)
                        except Exception:
                            return v
                    # format point dict
                    if isinstance(point, dict):
                        # convert sympy keys/values (keys are names) to readable dict
                        sol_dict = {}
                        for k, vv in point.items():
                            try:
                                sol_dict[str(k)] = float(vv)
                            except Exception:
                                sol_dict[str(k)] = vv
                        result_txt = f"Constrained Lagrange result:\nOptimal Value (Z): {_fmt_val(val):.6g}\nSolution: {format_solution(sol_dict)}"
                    else:
                        # fallback: show raw
                        result_txt = f"Constrained Lagrange result:\nOptimal Value (Z): {_fmt_val(val)}\nPoint: {point}"

            self.results_text.insert(tk.END, result_txt)

        elif method == "Unconstrained Lagrange":
            # call unconstrained solver
            u_res = unconstrained_problems(
                " + ".join([f"{c_coefs[i]}*x{i+1}" for i in range(len(c_coefs))]),
                [f"x{i+1}" for i in range(len(c_coefs))]
            )

            # Format output robustly
            if not u_res:
                result_txt = "No stationary maxima found (or no feasible unconstrained maxima)."
            else:
                # u_res is a list of (point, value) pairs (point can be dict for multivariate,
                # or a scalar for single-variable case)
                lines = ["Unconstrained Lagrange results:"]
                for idx, item in enumerate(u_res, start=1):
                    try:
                        point, val = item
                    except Exception:
                        # unexpected shape: just stringify
                        lines.append(f"{idx}. {item}")
                        continue

                    # format point
                    if isinstance(point, dict):
                        # convert sympy values
                        sol_dict = {}
                        for k, vv in point.items():
                            try:
                                sol_dict[str(k)] = float(vv)
                            except Exception:
                                sol_dict[str(k)] = vv
                        pt_str = format_solution(sol_dict)
                    else:
                        # single variable: point can be a sympy number
                        try:
                            pt_str = f"{float(point):.6g}"
                        except Exception:
                            pt_str = str(point)

                    # format value
                    try:
                        val_f = float(val)
                        val_str = f"{val_f:.6g}"
                    except Exception:
                        val_str = str(val)

                    lines.append(f"{idx}. Point: {pt_str}    Objective (Z): {val_str}")

                result_txt = "\n".join(lines)

            self.results_text.insert(tk.END, result_txt)


    # Preview helper 
    def update_preview(self):
        parts = []
        for i, e in enumerate(self.var_entries):
            txt = e.get().strip()
            if txt == "" or txt == "0":
                coef_str = "0"
            else:
                coef_str = txt
            parts.append(f"{coef_str}x{i+1}")

        if parts:
            obj = "Max Z = " + " + ".join(parts)
        else:
            obj = "Max Z = 0"

        self.preview_label.config(text="Objective Function: " + obj)



# -------------------------------------------------------------------- Method Implementations --------------------------------------------------------------------------------

# Graphical Method

# constraints [(coefficient list, c, sign), ...]
# objective is a list of coefficients [a, b] for ax + by
def graphical(obj,constraints):
    pl.figure(figsize=(7,6))
    x = np.linspace(0, 500, 400)
    points = []
    points.append(np.array([0,0]))  # Include origin
    
    # determine the points of each constraint
    for coff ,c ,s in constraints:
        a, b = coff
        x_y0 = c / a if a != 0 else None
        y_x0 = c / b if b != 0 else None
        
        # Plot line
        if b != 0:
            y = (c - a * x) / b
            y_plot = y.copy()
            y_plot[y < 0] = np.nan  # only positive quadrant
            pl.plot(x, y_plot, label=f"{a}x + {b}y {s} {c}")
        else:
            if a != 0:
                x0 = c / a
                pl.axvline(x0, label=f"{a}x + {b}y {s} {c}")
            
        # add axis intercept points
        if x_y0 is not None:
            points.append(np.array([x_y0, 0.0]))
        if y_x0 is not None:
            points.append(np.array([0.0, y_x0]))

    # Find intersection points
    for i in range(len(constraints)):
        (a1, b1), c1, _ = constraints[i]
        for j in range(i+1, len(constraints)):
            (a2, b2), c2, _ = constraints[j]
            A = np.array([[a1, b1], [a2, b2]])
            B = np.array([c1, c2])
            if np.linalg.det(A) != 0:
                p = np.linalg.solve(A, B)
                points.append(p)

    # check feasibility
    def is_feasible(point, constraints):
        x, y = point
        if x < 0 or y < 0:
            return False
        for (a,b), c, sign in constraints:
            val = a*x + b*y
            if sign == "<=" and val > c: return False
            if sign == ">=" and val < c: return False
            if sign == "=" and abs(val - c) > 1e-8: return False
        return True
    
    # remove duplicates
    unique_points = []
    for p in points:
        if not any(np.allclose(p, q) for q in unique_points):
            unique_points.append(p)
    #obtain the feasible points
    feasible_points = []
    for p in unique_points:
        if is_feasible(p, constraints):
            feasible_points.append(p)
        # if no feasible region
    if not feasible_points:
        pl.xlabel("x")
        pl.ylabel("y")
        pl.title("Graphical LPP Has No Feasible Region")
        pl.grid(True)
        pl.legend()
        pl.show()
        return"No feasible region found."
        
    # Evaluate objective function at feasible points
    z_a, z_b = obj
    z_values = [z_a*p[0] + z_b*p[1] for p in feasible_points]
    max_index = np.argmax(z_values)
    max_Z = z_values[max_index]
    optimal_points = [p for p, z in zip(feasible_points, z_values) if abs(z - max_Z) < 1e-6]

    feasible_sorted = sorted(feasible_points, key=lambda p: (p[0], p[1]))

    # fill feasible region
    xs = [p[0] for p in feasible_sorted]
    ys = [p[1] for p in feasible_sorted]
    pl.fill(xs, ys, alpha=0.3, color="pink", label="Feasible Region")

    # plot feasible points
    for p in feasible_points:
        pl.scatter(p[0], p[1], color="black")
        pl.text(p[0] , p[1] , f"({p[0]:.0f},{p[1]:.0f})", fontsize=8)

    # plot optimal point
    for max_point in optimal_points:
        pl.scatter(max_point[0], max_point[1], color="red", s=220, marker=".")
        pl.text(max_point[0], max_point[1], f"Optimal ({max_point[0]:.2f},{max_point[1]:.2f})", color="red", fontsize=10)
    # labels
    pl.xlabel("x")
    pl.ylabel("y")
    pl.title(f"Graphical LPP Solution Z={max_Z:.2f}")
    pl.grid(True)
    pl.legend()
    pl.show()
    return optimal_points
#----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Simplex Method Implementation

def simplex(A, b, c):
    A = np.array(A, float)
    b = np.array(b, float)
    c = np.array(c, float)

    m, n = A.shape

    # build tableau: objective row first
    tableau = np.zeros((m + 1, n + m + 1))

    # Objective row (first row)
    tableau[0, :n] = -c     # maximize → negative
    tableau[0, -1] = 0      # RHS of objective

    # Constraints (start from row 1)
    tableau[1:1+m, :n] = A                  # coeffs
    tableau[1:1+m, n:n+m] = np.eye(m)       # slack vars
    tableau[1:1+m, -1] = b                  # RHS

    basis = list(range(n, n + m))

    # simplex 
    while True:
        # choose entering
        cost_row = tableau[0, :-1]
        if np.all(cost_row >= 0):
            break
        entering = np.argmin(cost_row)

        # unbounded
        if np.all(tableau[1:, entering] <= 0):
            return "Unbounded", None, None

        # leaving row
        ratios = []
        for i in range(1, m+1):
            if tableau[i, entering] > 0:
                ratios.append(tableau[i, -1] / tableau[i, entering])
            else:
                ratios.append(np.inf)

        leaving = np.argmin(ratios) + 1
        if ratios[leaving - 1] == np.inf:
            return "Infeasible", None, None

        # pivot
        pivot = tableau[leaving, entering]
        tableau[leaving] /= pivot

        for r in range(m + 1):
            if r != leaving:
                tableau[r] -= tableau[r, entering] * tableau[leaving]

        basis[leaving - 1] = entering # convert tableau row to basis list index

    # extract solution
    x = np.zeros(n)
    for i, b_col in enumerate(basis):
        if b_col < n:
            x[b_col] = tableau[i + 1, -1]

    optimal_value = tableau[0, -1]

    # check alternative optimum
    alt_vars = []
    alt_solutions = []
    alt_points = []

    for j in range(n):
        # candidate alternative variable = non-basic + zero coefficient in Z-row
        if j not in basis and abs(tableau[0, j]) < 1e-9:
            alt_vars.append(j)

            # copy tableau to simulate pivot
            t = tableau.copy()

            # compute ratios for pivot on col j
            ratios = []
            for i in range(1, m+1):
                if t[i, j] > 0:
                    ratios.append(t[i, -1] / t[i, j])
                else:
                    ratios.append(np.inf)
            if all(r == np.inf for r in ratios):
                continue
            pivot_row = 1 + np.argmin(ratios)

            # pivot to produce alternative solution
            t[pivot_row, :] /= t[pivot_row, j]
            for r in range(m+1):
                if r != pivot_row:
                    t[r] -= t[r, j] * t[pivot_row]

            # extract alternative solution vector for original decision variables
            x_alt = np.zeros(n)
            new_basis = basis.copy()
            new_basis[pivot_row - 1] = j
            for i, b_col in enumerate(new_basis):
                if b_col < n:
                    x_alt[b_col] = t[i + 1, -1]
            alt_solutions.append({
                "enter_var": f"x{j+1}",
                "solution_vec": x_alt,
                "Z": t[0, -1]
            })
            # store up to 2 points for quick display
            if len(alt_points) < 2:
                alt_points.append(tuple(float(x_alt[k]) for k in range(n)))

    status = "Optimal"
    if len(alt_solutions) > 0:
        status = "Optimal - Multiple Solutions"

    # build return dict
    return {
        "solution": x,
        "optimal_value": optimal_value,
        "basis": basis,
        "final_tableau": tableau,
        "alt_vars": alt_vars,               
        "alt_solutions": alt_solutions,     
        "alt_points": alt_points,              
    }

#----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Big-M Method Implementation 

def big_m_method(c, A, b, signs, M=1e6):

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    m, n = A.shape
    slack = surplus = artificial = 0

    for s in signs:
        if s == "<=":
            slack += 1
        elif s == ">=":
            surplus += 1
            artificial += 1
        elif s == "=":
            artificial += 1

    total = n + slack + surplus + artificial

    # build variable names but tag slack/surplus/artificial with constraint index
    var_names = []
    for i in range(1, n+1):
        var_names.append(f"x{i}")
    # we'll create slack/surplus/artificial names per constraint as we insert them:
    slack_names = []
    surplus_names = []
    art_names = []

    # Prepare extended A and c
    A_ext = np.zeros((m, total))
    A_ext[:, :n] = A
    c_ext = np.zeros(total)
    c_ext[:n] = c

    slack_i = n
    surplus_i = n + slack
    art_i = n + slack + surplus

    si = su = ai = 0
    basic_vars = []

    # When adding slack/surplus/artificial, create names that include the constraint index (1-based)
    for i, s in enumerate(signs):
        if s == "<=":
            A_ext[i, slack_i + si] = 1
            basic_vars.append(slack_i + si)
            name = f"slack{si+1}"
            slack_names.append(name)
            si += 1
        elif s == ">=":
            A_ext[i, surplus_i + su] = -1
            A_ext[i, art_i + ai] = 1
            basic_vars.append(art_i + ai)
            sname = f"surplus{su+1}"
            aname = f"artificial{ai+1}"
            surplus_names.append(sname)
            art_names.append(aname)
            su += 1
            ai += 1
        elif s == "=":
            A_ext[i, art_i + ai] = 1
            basic_vars.append(art_i + ai)
            name = f"artificial{ai+1}"
            art_names.append(name)
            ai += 1

    # append the created extra var names to var_names in the same order used (slack, surplus, artificial)
    var_names.extend(slack_names)
    var_names.extend(surplus_names)
    var_names.extend(art_names)

    # column names include RHS
    col_names = var_names + ["RHS"]

    # Put big M in objective for artificial vars (artificial indices start at art_i)
    for bv in basic_vars:
        if bv >= art_i:
            c_ext[bv] = M

    # build tableau
    tableau = np.zeros((m + 1, total + 1))
    tableau[0, :-1] = c_ext
    tableau[1:, :-1] = A_ext
    tableau[1:, -1] = b

    # adjust objective row for initial basic vars
    for i, bv in enumerate(basic_vars):
        tableau[0, :] -= tableau[0, bv] * tableau[i+1, :]

    # simplex loop
    while True:
        z = tableau[0, :-1]
        cols = np.where(z < -1e-9)[0]
        if len(cols) == 0:
            break

        pivot_col = cols[np.argmin(z[cols])]

        ratios = []
        for i in range(1, m+1):
            if tableau[i, pivot_col] > 1e-9:
                ratios.append(tableau[i, -1] / tableau[i, pivot_col])
            else:
                ratios.append(np.inf)

        if all(r == np.inf for r in ratios):
            return {
                "status": "Unbounded",
                "solution": None,
                "Z": None,
                "final_tableau": tableau,
                "var_names": var_names,
                "col_names": col_names,
                "basic_vars_idx": basic_vars
            }

        pivot_row = 1 + np.argmin(ratios)

        tableau[pivot_row, :] /= tableau[pivot_row, pivot_col]
        for r in range(m+1):
            if r != pivot_row:
                tableau[r, :] -= tableau[r, pivot_col] * tableau[pivot_row, :]

        basic_vars[pivot_row - 1] = pivot_col

    # extract solution
    sol = np.zeros(total)
    for i, bv in enumerate(basic_vars):
        sol[bv] = tableau[i+1, -1]

    # infeasible if any artificial variable still > tol
    if artificial > 0 and any(sol[art_i:art_i+artificial] > 1e-6):
        return {
            "status": "Infeasible",
            "solution": None,
            "Z": None,
            "final_tableau": tableau,
            "var_names": var_names,
            "col_names": col_names,
            "basic_vars_idx": basic_vars
        }

    Z_opt = tableau[0, -1]

    # alternative solutions (brief)
    alt_vars = []
    alt_solutions = []
    for j in range(total):
        if j not in basic_vars and abs(tableau[0, j]) < 1e-9:
            alt_vars.append(j)
            t = tableau.copy()
            ratios = []
            for i in range(1, m+1):
                if t[i, j] > 1e-9:
                    ratios.append(t[i, -1] / t[i, j])
                else:
                    ratios.append(np.inf)
            if all(v == np.inf for v in ratios):
                continue
            pivot_row = 1 + np.argmin(ratios)
            t[pivot_row, :] /= t[pivot_row, j]
            for r in range(m+1):
                if r != pivot_row:
                    t[r, :] -= t[r, j] * t[pivot_row, :]
            new_basic = basic_vars.copy()
            new_basic[pivot_row - 1] = j
            sol_alt = np.zeros(total)
            for i, bv in enumerate(new_basic):
                sol_alt[bv] = t[i+1, -1]
            alt_solutions.append((var_names[j] if j < len(var_names) else f"v{j}", sol_alt[:n].copy()))

    return {
        "status": "Optimal",
        "solution": sol[:n],
        "Z": Z_opt,
        "basic_vars_idx": basic_vars,
        "basic_vars": [var_names[i] for i in basic_vars],
        "alt_vars": alt_vars,
        "alt_solutions": alt_solutions,
        "var_names": var_names,
        "col_names": col_names,
        "final_tableau": tableau
    }
#----------------------------------------------------------------------------------------------------------------------------------------------------------------


# Lagrange Multipliers Method Implementation

# constrained Optimization using Lagrange Multipliers

#the objective is a string representing the function
#the constraints is a list of tuples ((coefficients_list), rhs, sign)
#the vars is a list of variable names as strings
def lagrange(obj,const,vars):

    variables=dict(zip(vars, sp.symbols(vars)))
    objective = sp.sympify(obj, locals=variables)
    
    n_con=len(const)
    g = []  # equality constraints
    h = []  # inequality constraints
    lam_syms = [] #lambda symbols for equalities
    mu_syms = [] #mu symbols for inequalities

    # Separate constraints
    for con in range(n_con):
        coffecient ,c,sign=const[con]
        expr = sum(coffecient[i]*variables[vars[i]] for i in range(len(vars))) - c
        if sign == "=":
            g.append(expr)
            lam_syms.append(sp.symbols(f'lm{con}'))
        elif sign == "<=":
            h.append(expr)
            mu_syms.append(sp.symbols(f'mu{con}'))
        elif sign == ">=":
            expr = -(expr)   #to convert to <= 0
            h.append(expr)
            mu_syms.append(sp.symbols(f'mu{con}'))

    #lagrangian
    L = objective +(sum(lam*gi for lam, gi in zip(lam_syms, g)) + sum(mu*hi for mu, hi in zip(mu_syms, h)))

    #partial derivative respect to each variable
    equations = [sp.diff(L, v) for v in variables.values()]
    equations += g  # add equality constraints 
    equations += [mu*hi for mu, hi in zip(mu_syms, h)] # to add mu*hi=0 to check if hi=0 or mu=0

    #solve the system and extract all solutions
    solutions= sp.solve(equations, list(variables.values()) + lam_syms + mu_syms, dict=True)

    feasible_solutions = [] #to contain the feasible solutions
    for i in solutions:
        is_feasible=True
        for con in range(n_con):
            coffecient ,c,sign=const[con]
            val = sum(coffecient[j]*i[variables[vars[j]]] for j in range(len(vars))) - c #to build the constraint equation
            if sign == "=" and not sp.simplify(val)==0:
                is_feasible=False
            elif sign == "<=" and not val<=0:
                is_feasible=False
            elif sign == ">=" and not val>=0:
                is_feasible=False
        if is_feasible:
            f_val = objective.subs({variables[vars[k]]:i[variables[vars[k]]] for k in range(len(vars))}) # to calculate the objective function on this point
            feasible_solutions.append(( {vars[k]: i[variables[vars[k]]] for k in range(len(vars))}, f_val)) # append the solution as a tuple (point, objective value)
    if not feasible_solutions:
        return None
    for i in feasible_solutions:
        max_val=feasible_solutions[0][1]
        point=i[0]
        if i[1]>max_val:
            max_val=i[1]
            point=i[0]
    
 
    return point, max_val
#----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Unconstrained Optimization using Lagrange Multipliers

def unconstrained_problems(obj,vars):

    variables=dict(zip(vars, sp.symbols(vars)))#Create a dictionary mapping variable names to sympy symbols
    objective = sp.sympify(obj, locals=variables)#interpret the objective function string to a sympy expression where variables are defined in the locals
    if len(vars)==1: # Handle single-variable case
        variable=variables[vars[0]]
        derivative = sp.diff(objective, variable) #Compute the first derivative of the objective function with respect to the single variable
        critical_points = sp.solve(derivative, variable) #Solve for critical points by setting the first derivative to zero
        maxima_points = []
        for point in critical_points:
            second_derivative = sp.diff(objective, variable, 2) #Compute the second derivative
            second_derivative_at_point = second_derivative.subs(variable, point) #Evaluate the second derivative at the critical point
            if second_derivative_at_point < 0: #Check if the second derivative is negative (indicating a local maximum)
                maxima_points.append((point, objective.subs(variable, point))) #Store the maximum point and its corresponding objective value
        return maxima_points

    gradients = {v: sp.diff(objective, sym) for v, sym in variables.items()} #Compute the gradient (partial derivatives) of the objective function with respect to each variable
    #Solve the system of equations formed by setting each partial derivative to zero to find critical points
    critical_points = sp.solve(list(gradients.values()), list(variables.values()), dict=True)
    #hessian matrix computation
    h=[]
    for vi in vars:
        h.append([sp.diff(objective, variables[vi], variables[vj]) for vj in vars]) #second partial derivatives
    h=sp.Matrix(h)
    #Evaluate the Hessian at each critical point and determine its definiteness
   
    maxima_points = []
    for point in critical_points:
        h_at_point = h.subs({variables[v]: point[variables[v]] for v in vars})#substitute the critical point values into the Hessian matrix
        d = h_at_point.det()# to caculate the determinant 
        if d > 0 and h_at_point[0,0] < 0:# to get the maximam points
            maxima_points.append((point,objective.subs(point)))

    return maxima_points

# -----------------------------------------------------------------------------------------------

# Run app 
if __name__ == "__main__":
    app = LPGuiApp()
    app.mainloop()



