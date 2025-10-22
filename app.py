# # app.py
# import streamlit as st
# import pandas as pd
# import joblib  # Para carregar o modelo
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# # 1. Carregar o Modelo e as Features Salvas
# # Usa @st.cache_resource para carregar o modelo apenas uma vez, otimizando o desempenho
# @st.cache_resource
# def load_model_assets():
#     try:
#         model = joblib.load('penguin_species_predictor_model.pkl')
#         features = joblib.load('model_features.pkl')
#         classes = joblib.load('model_classes.pkl')
#         return model, features, classes
#     except FileNotFoundError:
#         st.error("Erro: Arquivos do modelo não encontrados. Por favor, execute 'train_model.py' primeiro.")
#         st.stop()


# model, model_features, model_classes = load_model_assets()

# # Título do Dashboard
# st.title('🐧 Preditor de Espécie de Pinguim')
# st.write(
#     "Este aplicativo prevê a espécie de um pinguim (Adelie, Chinstrap ou Gentoo) "
#     "com base em suas medidas físicas. Utilize os controles abaixo para inserir as características do pinguim."
# )

# # 2. Seção de Entrada de Dados do Usuário (Sidebar)
# st.sidebar.header('Parâmetros de Entrada do Pinguim')

# # Sliders e Selectboxes para as features

# bill_length_mm = st.sidebar.slider('Comprimento do Bico (mm)', 30.0, 60.0, 45.0)
# bill_depth_mm = st.sidebar.slider('Profundidade do Bico (mm)', 10.0, 25.0, 17.0)
# flipper_length_mm = st.sidebar.slider('Comprimento da Nadadeira (mm)', 170.0, 240.0, 200.0)
# body_mass_g = st.sidebar.slider('Massa Corporal (g)', 2500.0, 6500.0, 4000.0)
# island = st.sidebar.selectbox('Ilha', ['Torgersen', 'Biscoe', 'Dream'])
# sex = st.sidebar.selectbox('Sexo', ['Male', 'Female'])

# # 3. Pré-processamento da Entrada do Usuário
# # Cria um DataFrame Pandas com a entrada do usuário, na mesma ordem das features usadas no treinamento
# user_input_df = pd.DataFrame(
#     [[bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, island, sex]],
#     columns=model_features
# )

# st.subheader('Dados de Entrada do Usuário')
# st.write(user_input_df)

# # 4. Fazer a Previsão
# if st.sidebar.button('Prever Espécie'):
#     st.subheader('Resultado da Previsão')
#     try:
#         prediction = model.predict(user_input_df)
#         prediction_proba = model.predict_proba(user_input_df)

#         st.success(f"A espécie prevista para este pinguim é: **{prediction[0]}**")
#         st.write("Probabilidades para cada espécie:")

#         # Cria um DataFrame para exibir as probabilidades de forma organizada
#         proba_df = pd.DataFrame(prediction_proba, columns=model_classes).transpose()
#         proba_df.columns = ['Probabilidade']

#         # Exibe as probabilidades formatadas em porcentagem
#         st.dataframe(proba_df.style.format({"Probabilidade": "{:.2%}"}))

#         # Opcional: Visualização da probabilidade em gráfico
#         fig, ax = plt.subplots()
#         ax.bar(model_classes, proba_df['Probabilidade'])
#         ax.set_ylabel("Probabilidade")
#         ax.set_xlabel("Espécie")
#         ax.set_title("Probabilidades de Cada Espécie")
#         st.pyplot(fig)

#     except Exception as e:
#         st.error(f"Erro ao realizar a previsão: {e}")
#         ax.set_ylabel('Probabilidade')
#         ax.set_title('Probabilidade por Espécie')
#         st.pyplot(fig)

#     except Exception as e:
#         st.error(f"Ocorreu um erro ao fazer a previsão: {e}")
#         st.write("Verifique se os dados de entrada são válidos e se o modelo foi treinado corretamente.")

# # 5. Visualização de Dados (Opcional: para contexto)
# st.subheader('Contexto dos Dados de Pinguins (Amostra)')
# st.write(
#     "Abaixo, uma visualização dos dados originais para entender as distribuições."
# )

# # Carregar os dados originais novamente para visualização (sem processar)
# try:
#     original_df = sns.load_dataset('penguins')
#     original_df.dropna(inplace=True)
#     if '.' in original_df['sex'].unique():
#         original_df = original_df[original_df['sex'] != '.']

#     # Exemplo de scatter plot para mostrar a distribuição das espécies
#     fig_scatter, ax_scatter = plt.subplots()
#     sns.scatterplot(
#         data=original_df,
#         x='bill_length_mm',
#         y='bill_depth_mm',
#         hue='species',
#         ax=ax_scatter
#     )
#     ax_scatter.set_title('Comprimento vs. Profundidade do Bico por Espécie')
#     st.pyplot(fig_scatter)

#     # Exemplo de histograma para uma feature
#     fig_hist, ax_hist = plt.subplots()
#     sns.histplot(
#         original_df,
#         x='flipper_length_mm',
#         hue='species',
#         kde=True,
#         ax=ax_hist
#     )
#     ax_hist.set_title('Distribuição do Comprimento da Nadadeira por Espécie')
#     st.pyplot(fig_hist)

# except Exception as e:
#     st.warning(f"Não foi possível carregar os dados originais para visualização: {e}")

# app.py
import streamlit as st
import pandas as pd
import joblib  # Para carregar o modelo
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- IMAGEM DE CABEÇALHO ---
st.markdown(
    """
    <div style='text-align: center;'>
        <img src='https://allisonhorst.github.io/palmerpenguins/reference/figures/lter_penguins.png' 
             width='70%'>
    </div>
    """,
    unsafe_allow_html=True
)

# 1. Carregar o Modelo e as Features Salvas
@st.cache_resource
def load_model_assets():
    try:
        model = joblib.load('penguin_species_predictor_model.pkl')
        features = joblib.load('model_features.pkl')
        classes = joblib.load('model_classes.pkl')
        return model, features, classes
    except FileNotFoundError:
        st.error("Erro: Arquivos do modelo não encontrados. Por favor, execute 'train_model.py' primeiro.")
        st.stop()


model, model_features, model_classes = load_model_assets()

# Título do Dashboard
st.title('🐧 Preditor de Espécie de Pinguim')
st.write(
    "Este aplicativo prevê a espécie de um pinguim (Adelie, Chinstrap ou Gentoo) "
    "com base em suas medidas físicas. Utilize os controles abaixo para inserir as características do pinguim."
)

# --- IMAGENS DAS ESPÉCIES ---
col1, col2, col3 = st.columns(3)
with col1:
    st.image("https://commons.wikimedia.org/wiki/Special:FilePath/Pygoscelis_adeliae.png", caption="Adelie")
with col2:
    st.image("https://commons.wikimedia.org/wiki/Special:FilePath/Chinstrap_Penguin.jpg", caption="Chinstrap")
with col3:
    st.image("https://commons.wikimedia.org/wiki/Special:FilePath/Gentoo_Penguin.png", caption="Gentoo")

# 2. Seção de Entrada de Dados do Usuário (Sidebar)
st.sidebar.header('Parâmetros de Entrada do Pinguim')

bill_length_mm = st.sidebar.slider('Comprimento do Bico (mm)', 30.0, 60.0, 45.0)
bill_depth_mm = st.sidebar.slider('Profundidade do Bico (mm)', 10.0, 25.0, 17.0)
flipper_length_mm = st.sidebar.slider('Comprimento da Nadadeira (mm)', 170.0, 240.0, 200.0)
body_mass_g = st.sidebar.slider('Massa Corporal (g)', 2500.0, 6500.0, 4000.0)
island = st.sidebar.selectbox('Ilha', ['Torgersen', 'Biscoe', 'Dream'])
sex = st.sidebar.selectbox('Sexo', ['Male', 'Female'])

# 3. Pré-processamento da Entrada do Usuário
user_input_df = pd.DataFrame(
    [[bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, island, sex]],
    columns=model_features
)

st.subheader('📊 Dados de Entrada do Usuário')
st.write(user_input_df)

# 4. Fazer a Previsão
if st.sidebar.button('🔍 Prever Espécie'):
    st.subheader('🎯 Resultado da Previsão')
    try:
        prediction = model.predict(user_input_df)
        prediction_proba = model.predict_proba(user_input_df)

        st.success(f"A espécie prevista para este pinguim é: **{prediction[0]}**")
        st.write("Probabilidades para cada espécie:")

        proba_df = pd.DataFrame(prediction_proba, columns=model_classes).transpose()
        proba_df.columns = ['Probabilidade']

        st.dataframe(proba_df.style.format({"Probabilidade": "{:.2%}"}))

        fig, ax = plt.subplots()
        ax.bar(model_classes, proba_df['Probabilidade'])
        ax.set_ylabel('Probabilidade')
        ax.set_title('Probabilidade por Espécie')
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Ocorreu um erro ao fazer a previsão: {e}")
        st.write("Verifique se os dados de entrada são válidos e se o modelo foi treinado corretamente.")

# 5. Visualização de Dados (Opcional: para contexto)
st.subheader('📈 Contexto dos Dados de Pinguins (Amostra)')
st.write(
    "Abaixo, uma visualização dos dados originais para entender as distribuições."
)

try:
    original_df = sns.load_dataset('penguins')
    original_df.dropna(inplace=True)
    if '.' in original_df['sex'].unique():
        original_df = original_df[original_df['sex'] != '.']

    fig_scatter, ax_scatter = plt.subplots()
    sns.scatterplot(
        data=original_df,
        x='bill_length_mm',
        y='bill_depth_mm',
        hue='species',
        ax=ax_scatter
    )
    ax_scatter.set_title('Comprimento vs. Profundidade do Bico por Espécie')
    st.pyplot(fig_scatter)

    fig_hist, ax_hist = plt.subplots()
    sns.histplot(
        original_df,
        x='flipper_length_mm',
        hue='species',
        kde=True,
        ax=ax_hist
    )
    ax_hist.set_title('Distribuição do Comprimento da Nadadeira por Espécie')
    st.pyplot(fig_hist)

except Exception as e:
    st.warning(f"Não foi possível carregar os dados originais para visualização: {e}")
