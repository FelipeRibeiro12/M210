# programacao_linear.py
import pulp as pl
import numpy as np
import itertools

def _standardize_restrictions(rest):

    A = []
    b = []
    signs = []
    for r in rest:
        coefs = list(r[:-2])
        sinal = r[-2]
        bi = r[-1]

        if sinal == ">=":
            A.append([-float(x) for x in coefs])
            b.append(-float(bi))
            signs.append('le')
        elif sinal == "<=":
            A.append([float(x) for x in coefs])
            b.append(float(bi))
            signs.append('le')
        else:
            A.append([float(x) for x in coefs])
            b.append(float(bi))
            signs.append('eq')
    return np.array(A, dtype=float), np.array(b, dtype=float), signs

def programacao_linear(nvar, f_obj, rest):
    """
    Resolve o PPL e retorna:
    p_otimo (valores das nvar variáveis originais),
    lucro (valor objetivo),
    ps (preços-sombra, length = m),
    basic_vars (índices das variáveis (originais+slack) que formam a base),
    limites (lista de tuples (Δmin, Δmax) para cada restrição)
    """
    try:
        A_orig, b, signs = _standardize_restrictions(rest)
        m = A_orig.shape[0]
        n = nvar

        A_full = np.zeros((m, n + m), dtype=float)
        A_full[:, :n] = A_orig
        for i, s in enumerate(signs):
            if s == 'le':
                A_full[i, n + i] = 1.0 
            else:
                A_full[i, n + i] = 0.0

        model = pl.LpProblem("PPL", pl.LpMaximize)
        vars_orig = [pl.LpVariable(f"x{i+1}", lowBound=0) for i in range(n)]
        slacks = [pl.LpVariable(f"s{i+1}", lowBound=0) for i in range(m)]
        all_vars = vars_orig + slacks
        
        model += sum(float(f_obj[i]) * vars_orig[i] for i in range(n))
        
        for i in range(m):
            lhs = sum(A_full[i, j] * all_vars[j] for j in range(n + m))
            model += (lhs <= float(b[i])), f"R{i+1}"
        
        solver = pl.PULP_CBC_CMD(msg=False)
        model.solve(solver)
        
    except Exception as e:
        return 0, 0, 0, 0, 0

    p_otimo = [v.varValue for v in vars_orig]
    lucro = pl.value(model.objective)
    
    ps = []
    restr_names = [f"R{i+1}" for i in range(m)]
    
    try:
        ps = [model.constraints[name].pi for name in restr_names]
    
    except Exception:
        ps = [None] * m
    
    all_values = np.array([v.varValue if v.varValue is not None else 0.0 for v in all_vars], dtype=float)
    
    indices_cols = list(range(n + m))
    basic_vars = None
    xB0 = None
    B_inv = None
    
    nonzero_cols = [j for j in indices_cols if abs(all_values[j]) > 1e-8]
    
    if len(nonzero_cols) < m:
        nonzero_cols = indices_cols

    found = False
    
    for combo in itertools.combinations(nonzero_cols, m):
        A_sub = A_full[:, combo]
        
        try:
            if abs(np.linalg.det(A_sub)) < 1e-9:
                continue
            
            x_candidate = np.linalg.solve(A_sub, b)
            all_vals_combo = all_values[list(combo)]
            
            if np.allclose(x_candidate, all_vals_combo, atol=1e-6, rtol=1e-6):
                basic_vars = list(combo)
                xB0 = x_candidate
                B_inv = np.linalg.inv(A_sub)
                found = True
                break
        
        except Exception:
            continue
    
    if not found:
        for combo in itertools.combinations(indices_cols, m):
            A_sub = A_full[:, combo]
            try:
                if abs(np.linalg.det(A_sub)) < 1e-12:
                    continue
                x_candidate = np.linalg.solve(A_sub, b)
                all_vals_combo = all_values[list(combo)]
                if np.allclose(x_candidate, all_vals_combo, atol=1e-6, rtol=1e-6):
                    basic_vars = list(combo)
                    xB0 = x_candidate
                    B_inv = np.linalg.inv(A_sub)
                    found = True
                    break
            except Exception:
                continue
    
    limites = []
    if (basic_vars is None) or (B_inv is None) or (xB0 is None):
        limites = [(None, None) for _ in range(m)]
        
    else:
        for j in range(m):
            col = B_inv[:, j]
            lowers = []
            uppers = []
            
            for i in range(len(col)):
                a = col[i]
                xbi = xB0[i]
                if abs(a) < 1e-12:
                    continue
                
                bound = -xbi / a
                
                if a > 0:
                    lowers.append(bound)
                
                else:
                    uppers.append(bound)
            
            lower = max(lowers) if lowers else -np.inf
            upper = min(uppers) if uppers else np.inf

            if np.isneginf(lower):
                lower_val = None
                
            else:
                lower_val = float(lower)
                
            if np.isposinf(upper):
                upper_val = None
                
            else:
                upper_val = float(upper)
            
            limites.append((lower_val, upper_val))

    print("Retornando:", p_otimo, lucro, ps, basic_vars, limites)
    return p_otimo, lucro, ps, basic_vars, limites