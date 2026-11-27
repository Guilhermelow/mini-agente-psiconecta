
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("AULA 04 — EMBEDDINGS")
print("=" * 60)

print("\nCarregando o modelo de embeddings...")

modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

print("Modelo carregado com sucesso!")

textos = [
    "A TechStore vende notebooks e computadores.",
    "A loja aceita pagamentos via PIX e cartão de crédito.",
    "A garantia dos produtos é de 12 meses.",
    "A loja oferece serviços de manutenção de computadores.",
    "Uma receita de cuscuz utiliza flocos de milho."
]

embeddings = modelo.encode(textos)

print("\nQuantidade de textos:", len(textos))
print("Dimensão dos embeddings:", embeddings.shape)

pergunta = "Quais são as formas de pagamento?"

embedding_pergunta = modelo.encode([pergunta])

similaridades = cosine_similarity(
    embedding_pergunta,
    embeddings
)[0]

resultados = sorted(
    zip(textos, similaridades),
    key=lambda item: item[1],
    reverse=True
)

print("\nPERGUNTA:", pergunta)

print("\nRESULTADOS DA BUSCA:")
print("=" * 60)

for texto, similaridade in resultados:
    print(f"Similaridade: {similaridade:.4f}")
    print(f"Texto: {texto}")
    print("-" * 60)

print("\nTEXTO MAIS RELEVANTE:")
print(resultados[0][0])


import shutil
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

print("\n" + "=" * 60)
print("PARTE II — CRIANDO O BANCO VETORIAL DO FAQ")
print("=" * 60)

CAMINHO_PDF = "dados/faq_projeto.pdf"
CAMINHO_BANCO = "dados/banco_vetorial_faq"
NOME_COLECAO = "faq_colecao"

leitor = PdfReader(CAMINHO_PDF)
texto_pdf = "\n".join(pagina.extract_text() for pagina in leitor.pages)

pedacos = []
for linha in texto_pdf.splitlines():
    linha = linha.strip()

    if not linha or linha.isupper():
        continue

    if linha.endswith("?"):
        pedacos.append(linha)            
    elif pedacos:
        pedacos[-1] += " " + linha      

print("PDF lido:", CAMINHO_PDF)
print("Quantidade de pedaços (perguntas + respostas):", len(pedacos))
print("Exemplo de pedaço:", pedacos[0])

shutil.rmtree(CAMINHO_BANCO, ignore_errors=True)

funcao_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

cliente_chroma = chromadb.PersistentClient(path=CAMINHO_BANCO)
colecao = cliente_chroma.create_collection(
    name=NOME_COLECAO,
    embedding_function=funcao_embedding
)

colecao.add(
    documents=pedacos,
    ids=[f"faq_{i}" for i in range(len(pedacos))]
)

print("Banco salvo em:", CAMINHO_BANCO, "| coleção:", NOME_COLECAO)
print("Total de itens na coleção:", colecao.count())

pergunta_teste = "O atendimento é pago?"
resultado = colecao.query(query_texts=[pergunta_teste], n_results=2)

print("\nPERGUNTA DE TESTE:", pergunta_teste)
for texto in resultado["documents"][0]:
    print("-", texto)
