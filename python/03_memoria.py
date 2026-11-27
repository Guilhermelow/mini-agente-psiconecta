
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


print("=" * 60)
print("CHAMADA 1 — O usuário se apresenta")
print("=" * 60)

apresentacao = (
    "Oi! Meu nome é Ana\n"
    "e meu projeto é um sistema\n"
    "de estoque de uma farmácia."
)

resposta_1 = cliente.chat.completions.create(
    model=modelo,
    messages=[
        {"role": "user", "content": apresentacao}
    ]
)

texto_resposta_1 = resposta_1.choices[0].message.content

print("USER     :", apresentacao)
print("ASSISTANT:", texto_resposta_1)



print("\n" + "=" * 60)
print("CHAMADA 2 — Sem memória")
print("=" * 60)

pergunta = "Qual é o meu nome e qual é o meu projeto?"

resposta_2 = cliente.chat.completions.create(
    model=modelo,
    messages=[
        {"role": "user", "content": pergunta}
    ]
)

print("USER     :", pergunta)
print("ASSISTANT:", resposta_2.choices[0].message.content)



print("\n" + "=" * 60)
print("CHAMADA 3 — Com memória")
print("=" * 60)

historico = [
    {"role": "user", "content": apresentacao},
    {"role": "assistant", "content": texto_resposta_1},
    {"role": "user", "content": pergunta}
]

resposta_3 = cliente.chat.completions.create(
    model=modelo,
    messages=historico
)

texto_resposta_3 = resposta_3.choices[0].message.content

print("USER     :", pergunta)
print("ASSISTANT:", texto_resposta_3)


historico.append(
    {"role": "assistant", "content": texto_resposta_3}
)

print("\n" + "=" * 60)
print("CONCLUSÃO")
print("=" * 60)

print(
    "O modelo não possui memória automática entre chamadas "
    "independentes. Para manter o contexto da conversa, "
    "precisamos enviar o histórico de mensagens."
)
