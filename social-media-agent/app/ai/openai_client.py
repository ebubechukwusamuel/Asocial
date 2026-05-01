from openai import OpenAI
from app.config import settings

client = OpenAI(api_key=settings.OPENAI_API_KEY)


def generate_content(prompt: str, system_prompt: str = "", max_tokens: int = 2000) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content


def chat(messages: list[dict], system_prompt: str = "", max_tokens: int = 1000) -> str:
    full_messages = []
    if system_prompt:
        full_messages.append({"role": "system", "content": system_prompt})
    full_messages.extend(messages)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=full_messages,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content


def analyze_sentiment(text: str) -> str:
    prompt = f"Analyze the sentiment of this text and respond with only one word: positive, negative, or neutral.\n\nText: {text}"
    return generate_content(prompt, max_tokens=10).strip().lower()
