
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

chave_api = os.getenv("OPENAI_API_KEY")
modelo = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

if not chave_api or chave_api == "sua-chave-aqui":
    print("ERRO: A chave da API da OpenAI não foi configurada.")
    print("Adicione sua chave ao arquivo .env.")
    exit(1)

cliente = OpenAI(api_key=chave_api)

pergunta = "O que é Ciência de Dados?"

print("=" * 60)
print("CHAMADA 1 — Sem instrução de system")
print("=" * 60)

historico = [
    {"role": "user", "content": pergunta}
]

print("USER:", pergunta)

resposta = cliente.chat.completions.create(
    model=modelo,
    messages=historico
)

print("ASSISTANT:", resposta.choices[0].message.content)

print("\n" + "=" * 60)
print("CHAMADA 2 — Com instrução de system")
print("=" * 60)

sistema = (
    "Você é um professor explicando para uma criança de 8 anos. "
    "Responda em no máximo 2 frases simples, "
    "com uma analogia do dia a dia."
)

historico = [
    {"role": "system", "content": sistema},
    {"role": "user", "content": pergunta}
]

print("SYSTEM:", sistema)
print("USER:", pergunta)

resposta = cliente.chat.completions.create(
    model=modelo,
    messages=historico
)

print("ASSISTANT:", resposta.choices[0].message.content)
print("=" * 60)
