import gradio as gr
from openai import OpenAI

# Connexion au serveur API vLLM local (port 8000)
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

MODEL_NAME = "../qwen2.5-1.5b-ecommerce-merged"
SYSTEM_PROMPT = "You are a helpful and polite e-commerce customer support assistant."

def chat_with_vllm(message, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2,
        max_tokens=350,
        stream=True
    )

    partial_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            partial_response += delta
            yield partial_response

demo = gr.ChatInterface(
    fn=chat_with_vllm,
    title="Assistant Support Client E-Commerce (Qwen2.5-1.5B QLoRA + vLLM)",
    description="Chatbot fine-tuné sur Bitext Customer Support et propulsé par vLLM (PagedAttention & Continuous Batching).",
    examples=[
        "I want assistance to swap some items of order #45892",
        "How can I track my delivery?",
        "I want to cancel my subscription to the corporate newsletter",
        "I was charged twice for my order, I need a refund!"
    ]
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)