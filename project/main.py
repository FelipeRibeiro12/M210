import streamlit as st
import pandas as pd
import numpy as np
import copy
from programacao_linear import programacao_linear

st.markdown("""
<style>
.main {background-color: #f8f9fa;}
.block-container {padding-top: 2rem;}
.step-box {border:1px solid #e0e0e0; border-radius:8px; background:#fff; padding:1rem; margin-bottom:1rem;}
div.stButton > button {
    background-color: #28a745 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75em 2em !important;
    font-size: 1.1em !important;
    font-weight: bold !important;
    box-shadow: 0 2px 8px rgba(40,167,69,0.08);
    transition: background 0.2s;
}
div.stButton > button:hover {
    background-color: #218838 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 style="text-align:center;">PPL Simplex Tableau</h1>', unsafe_allow_html=True)
st.set_page_config(page_title="Simplex")

if "previous_result" not in st.session_state:
    st.session_state.previous_result = None

if "previous_input" not in st.session_state:
    st.session_state.previous_input = {}

# Funcao para padronizar valores decimais
def validate_decimal(value):
    return round(value, 2) if value is not None else value

st.markdown('<h2 style="text-align:center;">Configurações</h2>', unsafe_allow_html=True)

col_conf1, col_conf2 = st.columns(2)
num_variaveis = col_conf1.selectbox('Número de variáveis', [2, 3, 4])
num_restricoes = col_conf2.selectbox('Número de restrições', [1, 2, 3, 4, 5, 6], index=1)
objetivo = 'Maximizar'

st.markdown('<h2 style="text-align:center;">Função Objetivo</h2>', unsafe_allow_html=True)

cols_obj = st.columns(num_variaveis)
c_obj = []
var_names = ['a','b','c','d','e','f','g','h','i','j']

for i in range(num_variaveis):
    val = cols_obj[i].text_input('', value='1', key=f'c{i}')
    try:
        coef = float(val.replace(',', '.'))
    except ValueError:
        coef = 0.0
    c_obj.append(coef)

st.write('**Verifique:**')
st.write('Z = ' + ' '.join([f'{c_obj[i]:+g}{var_names[i]}' for i in range(num_variaveis)]))

st.markdown('<h2 style="text-align:center;">Restrições</h2>', unsafe_allow_html=True)

# Restricao fixa das variaveis existentes
cols_extra = st.columns([0.7, 2, 1, 1])
cols_extra[0].markdown('<div style="display:flex;align-items:center;justify-content:center;height:100%;font-weight:bold;">R0</div>', unsafe_allow_html=True)
vars_str = ', '.join([var_names[i] for i in range(num_variaveis)])
cols_extra[1].markdown(f"<div style='padding:8px 0;font-weight:bold'>{vars_str}</div>", unsafe_allow_html=True)
extra_sinal = cols_extra[2].selectbox('', ['>=', '=', '<='], key='extra_sinal')
extra_valor = cols_extra[3].text_input('', value=0, key='extra_valor')

# Lista para restricoes
restricoes = []

# Formulário das restricoes
for i in range(num_restricoes):
    cols = st.columns([0.7] + [1] * num_variaveis + [1, 1])
    cols[0].markdown(f'<div style="display:flex;align-items:center;justify-content:center;height:100%;font-weight:bold;">R{i+1}</div>', unsafe_allow_html=True)

    row = []
    for j in range(num_variaveis):
        val = cols[j + 1].text_input('', value='1', key=f'a{i}{j}')
        try:
            coef = float(val.replace(',', '.'))
        except ValueError:
            coef = 0.0
        row.append(coef)

    sinal = cols[num_variaveis + 1].selectbox('', ['<=', '>='], key=f'tipo{i}')
    limite_val = cols[num_variaveis + 2].text_input('', value='1', key=f'b{i}')

    try:
        limite = float(limite_val.replace(',', '.'))
    except ValueError:
        limite = 0.0

    row.extend([sinal, limite])
    restricoes.append(row)

st.write('**Verifique:**')
for i, row in enumerate(restricoes):
    row_str = ' '.join([f'{row[j]:+g}{var_names[j]}' for j in range(num_variaveis)])
    st.write(f"R{i+1}: {row_str} {row[-2]} {row[-1]}")

calcular = st.button('Calcular', use_container_width=True)

if calcular:
    try:
        # Ajuste de sinais
        c_obj_calc = c_obj if objetivo == 'Maximizar' else [-v for v in c_obj]

        # Chamada do solver simplex
        result = programacao_linear(num_variaveis, c_obj_calc, restricoes)

        # Guarda resultados na sessão para analises posteriores
        st.session_state.previous_result = result
        st.session_state.previous_input = {
            "restricoes": copy.deepcopy(restricoes),
            "psombra": result[2]
        }

    except Exception as e:
        st.error(f"Erro ao calcular solução inicial: {e}")

if st.session_state.previous_result is not None:

    p_otimo_init, lucro_init, ps_init, basic_vars_init, limites_init = st.session_state.previous_result

    lucro_otimo = lucro_init if objetivo == 'Maximizar' else -lucro_init

    st.success(f"**Lucro Ótimo (Z):** {lucro_otimo:.2f}")

    st.subheader("Solução Ótima")
    df_sol = pd.DataFrame(
        [(var_names[i], f"{val:.2f}") for i, val in enumerate(p_otimo_init)],
        columns=["Variável", "Valor Ótimo"]
    )
    st.table(df_sol)

    st.subheader("Preços Sombra")
    df_ps = pd.DataFrame(
        [(f"R{i+1}", f"{ps_init[i]:.2f}") for i in range(len(ps_init))],
        columns=["Restrição", "Preço Sombra"]
    )
    st.table(df_ps)

if st.session_state.previous_result is not None:

    st.subheader('Variações nas restrições')

    alteracoes = []
    restricoes_var = copy.deepcopy(st.session_state.previous_input["restricoes"])

    cols_var = st.columns(num_restricoes)

    for i in range(num_restricoes):
        alter = validate_decimal(cols_var[i].number_input(f'Variação Δ b{i+1}', value=0.0, key=f'alt_{i}', format='%0.2f'))
        alteracoes.append(alter)
        restricoes_var[i][-1] += alter

    testar = st.button('Testar alterações', key='testar_alteracoes_persist', use_container_width=True)

    if testar:
        try:
            c_obj_calc = c_obj if objetivo == 'Maximizar' else [-v for v in c_obj]

            novo_resultado = programacao_linear(num_variaveis, c_obj_calc, restricoes_var)
            p_otimo, lucro, ps, basic_vars_novo, limites = novo_resultado

            p0, l0, ps0, basic_vars_original, limites_orig = st.session_state.previous_result

            solver_inviavel = (lucro is None or any(v is None for v in p_otimo))

            if basic_vars_original is None or basic_vars_novo is None:
                base_mudou = False
            else:
                base_mudou = set(basic_vars_original) != set(basic_vars_novo)

            b_original = [r[-1] for r in st.session_state.previous_input["restricoes"]]
            b_novo = [r[-1] for r in restricoes_var]
            deltas = [b_novo[j] - b_original[j] for j in range(len(b_original))]

            if (not isinstance(limites, list)) or (len(limites) != len(deltas)):
                dentro_dos_limites = False
            else:
                dentro_dos_limites = True
                for j, delta in enumerate(deltas):
                    dmin, dmax = limites[j]
                    lower_ok = True if dmin is None else (delta >= dmin - 1e-9)
                    upper_ok = True if dmax is None else (delta <= dmax + 1e-9)
                    if not (lower_ok and upper_ok):
                        dentro_dos_limites = False
                        break

            if solver_inviavel:
                st.error("Alterações inviáveis! (solver não encontrou solução)")
            elif base_mudou or not dentro_dos_limites:
                st.error("Alterações inviáveis! (fora do intervalo de validade — base ótima muda)")
            else:
                lucro_novo = lucro if objetivo == 'Maximizar' else -lucro

                st.success("Alterações são viáveis!")
                st.success(f"Novo lucro ótimo: {lucro_novo:.2f}")

                st.subheader("Nova solução ótima:")
                df_sol2 = pd.DataFrame(
                    [(var_names[i], f"{val:.2f}") for i, val in enumerate(p_otimo)],
                    columns=["Variável", "Valor Ótimo"]
                )
                st.table(df_sol2)

                st.subheader("Novos Preços Sombra")
                df_ps2 = pd.DataFrame(
                    [(f"R{i+1}", f"{ps[i]:.2f}") for i in range(len(ps))],
                    columns=["Restrição", "Preço Sombra"]
                )
                st.table(df_ps2)

                st.subheader("Limites de validade dos preços-sombra (Δb)")
                def format_limit(val):
                    return "±∞" if val is None else f"{val:.2f}"

                tabela_lim = pd.DataFrame(
                    [(f"R{i+1}", format_limit(lim[0]), format_limit(lim[1])) for i, lim in enumerate(limites)],
                    columns=["Restrição", "Δb mínimo", "Δb máximo"]
                )
                st.table(tabela_lim)

        except Exception as e:
            st.error(f"Erro ao verificar viabilidade: {e}")