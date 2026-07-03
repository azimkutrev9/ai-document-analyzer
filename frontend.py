import streamlit as st
import requests

# Настройки на страницата
st.set_page_config(page_title="Корпоративен AI Асистент", page_icon="🤖", layout="centered")

# Основно заглавие
st.title("🤖 Enterprise AI Assistant")
st.markdown("Задай въпрос към твоите корпоративни документи.")

# Странична лента за управление на файлове
with st.sidebar:
    st.header("📂 Документи")

    # Визуален компонент за избиране на файл
    uploaded_file = st.file_uploader("Качи PDF файл", type=["pdf"])

    # Бутон за изпращане към FastAPI
    if st.button("Обработи файла"):
        if uploaded_file is not None:
            with st.spinner("Документът се обработва..."):
                # Тук "опаковаме" файла, за да го пратим на бекенда
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}

                # Изпращаме POST заявка към твоя FastAPI сървър
                response = requests.post("http://127.0.0.1:8000/upload", files=files)

                if response.status_code == 200:
                    st.success("Файлът е успешно векторизиран и запазен в базата данни!")
                else:
                    st.error(f"Възникна грешка: {response.text}")
        else:
            st.warning("Моля, избери файл първо.")

st.subheader("💬 Чат с документа")

# 1. Инициализиране на паметта за чата (Session State)
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Показване на историята на чата (минаваме през всички стари съобщения)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Поле за въвеждане на нов въпрос
if prompt := st.chat_input("Попитай нещо за качения документ..."):

    # Веднага показваме въпроса на екрана
    with st.chat_message("user"):
        st.markdown(prompt)

    # Записваме въпроса в паметта
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 4. Изпращаме въпроса към нашия FastAPI бекенд
    with st.chat_message("assistant"):
        with st.spinner("Асистентът търси в документите и мисли..."):
            try:
                # Извикваме твоя /chat ендпойнт (внимавай за порта, ако си го сменял)
                payload = {
                    "query": prompt,
                    "history": st.session_state.messages[:-1]
                }

                response = requests.post("http://127.0.0.1:8000/chat", json=payload)

                if response.status_code == 200:
                    data = response.json()

                    # Проверяваме дали бекендът ни е върнал нашата къстъм грешка (от try-except блока)
                    if "error" in data:
                        st.error(data["error"])
                        st.write(data.get("details", ""))
                    else:
                        answer = data["answer"]
                        sources = data["sources"]

                        # Показваме отговора на Gemini
                        st.markdown(answer)

                        # Enterprise практика: Показваме източниците в падащо меню, за да не заема място
                        if sources:
                            with st.expander("🔍 Виж намерените параграфи в документа"):
                                for i, source in enumerate(sources):
                                    st.info(f"**Извадка {i + 1}:**\n\n{source}")

                        # Записваме отговора в паметта, за да не изчезне при следващия въпрос
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    st.error(f"Грешка от сървъра: HTTP {response.status_code}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "🚨 Не мога да се свържа с бекенда. Увери се, че FastAPI сървърът (uvicorn) работи в другия терминал!")

