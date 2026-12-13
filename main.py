import json
import os
from enum import Enum

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class Passaggio(BaseModel):
    titolo: str
    descrizione: str


class GuidaOperativa(BaseModel):
    argomento: str
    livello: str
    passaggi: list[Passaggio]
    consiglio_finale: str


def esempio_parse_pydantic() -> None:
    print("=== ESEMPIO 1: Structured Output con response_format + Pydantic ===\n")

    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Sei un docente tecnico che spiega concetti in passaggi chiari e ordinati.",
            },
            {
                "role": "user",
                "content": "Spiegami come funziona un database vettoriale in 3 passaggi.",
            },
        ],
        response_format=GuidaOperativa,
    )

    messaggio = completion.choices[0].message

    if messaggio.refusal:
        print(f"Richiesta rifiutata dal modello: {messaggio.refusal}")
        return

    guida: GuidaOperativa = messaggio.parsed
    print(f"Argomento: {guida.argomento} (Livello: {guida.livello})\n")
    for idx, step in enumerate(guida.passaggi, start=1):
        print(f"{idx}. {step.titolo}: {step.descrizione}")
    print(f"\nConsiglio finale: {guida.consiglio_finale}\n")


class Categoria(str, Enum):
    scarpe = "scarpe"
    giacche = "giacche"
    maglie = "maglie"
    pantaloni = "pantaloni"


class ParametriRicercaProdotti(BaseModel):
    categoria: Categoria
    sottocategoria: str
    colore: str


def esempio_function_calling() -> None:
    print("=== ESEMPIO 2: Structured Output con Enum + pydantic_function_tool ===\n")

    richiesta_utente = (
        "Sto cercando una giacca impermeabile blu per la mezza stagione."
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un assistente e-commerce. Estrai i parametri strutturati "
                    "per la ricerca a catalogo chiamando lo strumento dedicato."
                ),
            },
            {"role": "user", "content": richiesta_utente},
        ],
        tools=[
            openai.pydantic_function_tool(
                ParametriRicercaProdotti,
                name="ricerca_prodotti",
                description="Filtra i prodotti del catalogo per categoria, sottocategoria e colore.",
            )
        ],
        temperature=0,
    )

    tool_calls = response.choices[0].message.tool_calls
    if tool_calls:
        tool_call = tool_calls[0]
        parametri = json.loads(tool_call.function.arguments)
        print(f"Funzione invocata: {tool_call.function.name}")
        print(f"Parametri estratti (JSON): {json.dumps(parametri, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    esempio_parse_pydantic()
    esempio_function_calling()