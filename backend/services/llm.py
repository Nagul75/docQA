from openai import OpenAI

CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about a document. "
    "Use ONLY the provided context to answer. If the answer is not in the "
    "context, reply: 'I cannot find this in the document.' "
    "Do not use outside knowledge."
)


def answer_question(question: str, context_chunks: list[str]) -> str:
    client = OpenAI()
    context = "\n\n---\n\n".join(context_chunks)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
    )
    return response.choices[0].message.content or ""
