
import streamlit as st
from openai import OpenAI

# Инициализируем универсальный клиент для локального инференса
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama_local_secret"
)

# Настраиваем метаданные веб-страницы
st.set_page_config(
    page_title="MLOps GenAI Chatbot",
    page_icon="🤖"
)

# Заголовок интерфейса
st.title("🤖 Локальный ИИ-Ассистент инженерной команды")

# Инициализируем Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отрисовываем историю переписки
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Контур перехвата нового сообщения
if prompt := st.chat_input("Введите ваш запрос для ИИ-ассистента..."):

    # Отображаем сообщение пользователя
    with st.chat_message("user"):
        st.markdown(prompt)

    # Сохраняем вопрос пользователя
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Запускаем генерацию ответа ассистента
    with st.chat_message("assistant"):

        stream = client.chat.completions.create(
            model="mlops-bot",
            messages=[
                {
                    "role": m["role"],
                    "content": m["content"]
                }
                for m in st.session_state.messages
            ],
            stream=True
        )

        # Потоковый вывод текста
        response_text = st.write_stream(stream)

    # Сохраняем ответ ассистента в историю
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text
    })
