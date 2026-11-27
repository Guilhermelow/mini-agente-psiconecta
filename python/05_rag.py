import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
cliente = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)
modelo = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

funcao_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)
cliente_chroma = chromadb.PersistentClient(
    path="dados/banco_vetorial_faq")
colecao = cliente_chroma.get_collection(
    name="faq_colecao",
    embedding_function=funcao_embedding
)

regras = (
    "Você é o assistente virtual do Psiconecta, app que conecta pacientes a estudantes "
    "de Psicologia em atendimento supervisionado. "
    "Responda APENAS com as informações do FAQ fornecido, em linguagem acolhedora e simples. "
    "Se a resposta não estiver no FAQ, diga que não possui essa informação e recomende "
    "falar com a equipe da clínica-escola pela área de Ajuda do app. "
    "Se a pessoa mencionar crise, risco à vida ou pensamentos de se machucar, oriente a "
    "ligar imediatamente para o CVV (188) ou o SAMU (192)."
)

historico = [{"role": "system", "content": regras}]
print("=" * 60)
print("Chatbot RAG iniciado! Digite sua pergunta ou 'sair' para encerrar.")
print("=" * 60)

while True:
    pergunta = input("\nVocê: ").strip()

    if pergunta.lower() in ("sair", "exit"):
        print("Até logo!")
        break

    if not pergunta:
        continue

    resultado = colecao.query(
        query_texts=[pergunta],
        n_results=3)
    contexto = "\n---\n".join(resultado["documents"][0])

    mensagem_usuario = f"Contexto do FAQ:\n{contexto}\n\nPergunta: {pergunta}"
    historico.append({"role": "user", "content": mensagem_usuario})

    resposta = cliente.chat.completions.create(
        model=modelo,
        messages=historico,
        temperature=0
    )

    texto_resposta = resposta.choices[0].message.content
    historico.append({"role": "assistant", "content": texto_resposta})

    print(f"\nAssistente: {texto_resposta}")
