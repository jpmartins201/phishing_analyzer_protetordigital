# %% [markdown]
# ### Passo 1: Configuração inicial - instalação de bibliotecas

# %%
!pip install pandas matplotlib nltk

# %% [markdown]
# #### Importação de bibliotecas

# %%
import mailbox
import pandas as pd
import re
import matplotlib.pyplot as plt
from email.policy import default
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

nltk.download('stopwords')

# %% [markdown]
# ### Passo 2: Carregamento dos dados 
# 
# #### Função para extrair corpos de e-mails do .mbox

# %%
def extrair_corpos_mbox(caminho_mbox):
    mbox = mailbox.mbox(caminho_mbox)
    corpos = []
    
    for mensagem in mbox:
        corpo = ""
        if mensagem.is_multipart():
            for part in mensagem.walk():
                if part.get_content_type() == 'text/plain':
                    try:
                        corpo = part.get_payload(decode=True).decode('utf-8', errors='replace')
                        break
                    except UnicodeDecodeError:
                        corpo = part.get_payload(decode=True).decode('latin-1', errors='replace')
        else:
            try:
                corpo = mensagem.get_payload(decode=True).decode('utf-8', errors='replace')
            except UnicodeDecodeError:
                corpo = mensagem.get_payload(decode=True).decode('latin-1', errors='replace')
        
        corpos.append(corpo)
    
    return pd.DataFrame({'message': corpos, 'phishing': 0})

# %% [markdown]
# #### Carregar dados legítimos (.mbox) e phishing (csv)

# %%
# Carregar e-mails legítimos
df_legitimos = extrair_corpos_mbox('all_emails.mbox')

# Carregar dados de phishing (exemplo)
df_phishing = pd.read_csv('phishing.csv')  # Assume colunas 'mensagem' e 'phishing=1'

# Combinar datasets
df = pd.concat([df_legitimos, df_phishing], ignore_index=True)

# %% [markdown]
# ### Passo 3: Exploração inicial dos dados 
# 
# #### Estatísticas básicas

# %%
print(f"Total de e-mails: {len(df)}")
print("\nDistribuição de classes:")
print(df['phishing'].value_counts())

# Plotar distribuição
plt.figure(figsize=(6, 4))
df['phishing'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Distribuição de Classes (0: Legítimo, 1: Phishing)')
plt.xticks(rotation=0)
plt.show()

# %% [markdown]
# #### Amostras aleatórias

# %%
print("\nAmostra de e-mails legítimos:")
print(df[df['phishing'] == 0]['message'].sample(2).values)

print("\nAmostra de e-mails de phishing:")
print(df[df['phishing'] == 1]['message'].sample(2).values)

# %% [markdown]
# ### Passo 4: Pré-processamento
# 
# #### Função de limpeza

# %%
def preprocessar_texto(texto):
    # Garantir que o texto é string (caso haja números ou outros tipos)
    texto = str(texto)
    
    # Converter para minúsculas
    texto = texto.lower()
    
    # Remover URLs
    texto = re.sub(r'http\S+', '[URL]', texto)
    
    # Remover HTML
    try:
        texto = BeautifulSoup(texto, 'html.parser').get_text()
    except:
        pass  # Ignora erros de parsing
    
    # Remover caracteres especiais e números
    texto = re.sub(r'[^a-záéíóúàêôãõç\s]', ' ', texto)
    
    # Tokenização e remoção de stopwords
    tokens = texto.split()
    stop_words = set(stopwords.words('portuguese'))
    tokens = [token for token in tokens if token not in stop_words]
    
    # Stemming (opcional)
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(token) for token in tokens]
    
    return ' '.join(tokens)

# %% [markdown]
# #### Aplicar pré-processamento

# %%
# Verificar valores nulos
print(f"Valores nulos antes da remoção: {df['message'].isnull().sum()}")

# Remover linhas onde 'mensagem' é nula
df = df.dropna(subset=['message']).reset_index(drop=True)

print(f"\nTotal de linhas após remoção: {len(df)}")

# %%
# Exemplo antes/depois
print("Antes:", df['message'].sample(2).values, "...")
df['message'] = df['message'].apply(preprocessar_texto)
print("\nDepois:", df['message'].sample(2).values, "...")

print("\nValores nulos após todas as etapas:")
print(df.isnull().sum())

# %% [markdown]
# ### Passo 5: Salvamento do dataset pré-processado

# %%
df.to_csv('dataset_preprocessado.csv', index=False)
print("Dataset salvo!")

# %% [markdown]
# ### Passo 6: Vetorização de texto
# #### Objetivo: Converter texto pré-processado em representação numérica (features)
# #### Importar bibliotecas

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# %% [markdown]
# #### Dividir dados em treino e teste

# %%
# Divisão estratificada (mantém proporção das classes)
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], 
    df['phishing'], 
    test_size=0.2, 
    stratify=df['phishing'], 
    random_state=42
)

print(f"Treino: {len(X_train)} amostras\nTeste: {len(X_test)} amostras")

# %% [markdown]
# #### Vetorização com TF-IDF
# TF-IDF (Term Frequency-Inverse Document Frequency) é preferível a Bag-of-Words para phishing, pois penaliza palavras muito frequentes (ex: "senha") que podem aparecer em ambas as classes.

# %%
# Configurar o vetorizador
tfidf = TfidfVectorizer(
    max_features=5000,      # Limita o número de features (evita overfitting)
    ngram_range=(1, 2),    # Captura unigramas e bigrams (ex: "clique aqui")
    min_df=2,               # Ignora termos que aparecem em menos de 2 documentos
    max_df=0.95             # Ignora termos que aparecem em >95% dos documentos
)

# Aplicar aos dados de treino
X_train_tfidf = tfidf.fit_transform(X_train)

# Transformar dados de teste (sem fit para evitar data leakage)
X_test_tfidf = tfidf.transform(X_test)

print(f"Dimensões da matriz TF-IDF (treino): {X_train_tfidf.shape}")

# %% [markdown]
# ### Passo 7: Treinamento do modelo (Naive Bayes)
# #### Importar e treinar o modelo

# %%
from sklearn.naive_bayes import MultinomialNB

# Inicializar o modelo
model = MultinomialNB(alpha=0.1)  # alpha para Laplace smoothing

# Treinar
model.fit(X_train_tfidf, y_train)

# %% [markdown]
# #### Visualizar features importantes

# %%
# Extrair palavras e pesos
feature_names = tfidf.get_feature_names_out()
log_prob_phishing = model.feature_log_prob_[1, :]  # Classe phishing=1

# Top 10 palavras associadas a phishing
top_phishing_words = sorted(zip(log_prob_phishing, feature_names), reverse=True)[:10]
print("Palavras mais associadas a phishing:")
for prob, word in top_phishing_words:
    print(f"{word}: {prob:.2f}")

# %% [markdown]
# ### Passo 8: Avaliação do modelo
# #### Fazer previsões

# %%
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Prever no conjunto de teste
y_pred = model.predict(X_test_tfidf)

# %% [markdown]
# #### Métricas de classificação

# %%
print(classification_report(y_test, y_pred, target_names=["Não Phishing", "Phishing"]))

# %% [markdown]
# #### Matriz de confusão

# %%
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Não Phishing", "Phishing"])
disp.plot(cmap='Blues')
plt.title('Matriz de Confusão')
plt.show()

# %% [markdown]
# #### Curva ROC-AUC (se desbalanceado)

# %%
from sklearn.metrics import RocCurveDisplay

y_probs = model.predict_proba(X_test_tfidf)[:, 1]  # Probabilidades da classe 1
RocCurveDisplay.from_predictions(y_test, y_probs)
plt.title('Curva ROC')
plt.show()

# %% [markdown]
# ### Passo 9: Interpretação do Modelo
# #### Explicar uma Previsão

# %%
# Exemplo de mensagem nova
nova_mensagem = ["urgente: sua conta foi bloqueada clique em [URL] para desbloquear"]

# Pré-processar e vetorizar
nova_limpa = preprocessar_texto(nova_mensagem[0])
nova_vetorizada = tfidf.transform([nova_limpa])

# Prever
probabilidade = model.predict_proba(nova_vetorizada)[0][1]
print(f"Probabilidade de phishing: {probabilidade:.2%}")

# %% [markdown]
# #### Salvar Modelo e Vetorizador

# %%
import joblib

joblib.dump(model, 'modelo_phishing.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')


