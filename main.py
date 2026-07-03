import os
from langchain_google_genai import ChatGoogleGenerativeAI
from fastapi import FastAPI, UploadFile, File
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from pydantic import BaseModel

class QuestionRequest(BaseModel):
    query: str

app = FastAPI(title="Enterprise AI Assistant API")

TEMP_DIR = "temp_files"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.get("/health")
def health_check():
    return {"status": "Enterprise AI Assistant API is running"}

# 2. Твоят перфектен код
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    temp_file_path = os.path.join(TEMP_DIR, file.filename)

    with open(temp_file_path, "wb") as buffer:
        buffer.write(await file.read())

    try:
        # 3. Инициализираме LangChain лоадера
        loader = PyPDFLoader(temp_file_path)

        # 4. Зареждаме документа (това извлича текста по страници)
        pages = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Максимален брой символи в парче
            chunk_overlap=200,  # Колко символа да се застъпват между парчетата
            length_function=len
        )

        # 5. Вземаме кратко превю от първата страница (ако документът не е празен)
        chunks = text_splitter.split_documents(pages)

        if not chunks:
            return {
                "error": "Не успях да извлека никакъв текст от този файл. Увери се, че PDF документът съдържа маркируем текст, а не е просто сканирана снимка."}

        # Инициализираме безплатен модел за embeddings
        embeddings_model = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

        # Създаваме (или обновяваме) векторната база данни
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings_model,
            persist_directory="chroma_db"  # Папката, където ще се запише базата
        )


        return {
            "filename": file.filename,
            "status": "Document chunked and saved to Vector DB",
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "first_chunk_preview": chunks[0].page_content[:200] if chunks else ""
        }

    finally:
        # 6. Enterprise стандарт: Винаги изтриваме временния файл след обработка
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)




@app.post("/search")
async def ask_question(request: QuestionRequest):
    embeddings_model = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

    vector_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings_model)

    results = vector_store.similarity_search(request.query, k=3)

    formatted_results = []

    for doc in results:
        match_data = {
            "text":doc.page_content,
            "meta": doc.metadata
        }
        formatted_results.append(match_data)

    return {
        "question": request.query,
        "matches": formatted_results
    }


os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY_HERE"


class ChatRequest(BaseModel):
    query: str

class ChatRequest(BaseModel):
    query: str
    history: list | None = None


@app.post("/chat")
def chat_with_document(request: ChatRequest):
    # 1. Retrieval: Намираме най-точните параграфи (използваме новия многоезичен модел)
    embeddings_model = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    vector_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings_model)
    results = vector_store.similarity_search(request.query, k=3)

    # 2. Augmented: Събираме текста от намерените параграфи в една голяма променлива
    context_text = "\n\n".join([doc.page_content for doc in results])

    safe_history = request.history or []
    # 3. Подготвяме промпта за езиковия модел
    history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in safe_history])

    prompt = f"""
        Ти си интелигентен AI асистент, създаден да анализира корпоративни документи. 
        По-долу ти е предоставен контекст, извлечен от файл, както и история на разговора до момента. 

        Важно: Текстът в контекста може да е леко накъсан или разбъркан заради автоматичното PDF извличане. 
        Твоята задача е да се опиташ логически да сглобиш смисъла и да отговориш на въпроса максимално изчерпателно и свързано, базирайки се на тези данни. 
        Разрешено ти е да използваш общите си знания, за да разтълкуваш фрагментите и да формулираш добре отговора, но основните факти трябва да произлизат от документа.
        Само ако в текста абсолютно никъде не се засяга темата, учтиво отговори, че не намираш тази конкретна информация в качения файл.

        Контекст:
        {context_text}

        Предишен разговор с потребителя:
        {history_text}

        Въпрос: {request.query}
        """

    # 4. Generation: Пращаме го към Gemini
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")
        ai_response = llm.invoke(prompt)

        # 5. Връщаме успешния отговор
        # 1. Вземаме суровия отговор от Gemini
        raw_answer = ai_response.content

        # 2. Интелигентно филтриране: Ако Gemini е върнал списък с метаданни, вадим само текста
        if isinstance(raw_answer, list):
            clean_text = "".join([item["text"] for item in raw_answer if "text" in item])
        else:
            clean_text = raw_answer

        # 3. Връщаме изчистения отговор към Streamlit
        return {
            "question": request.query,
            "answer": clean_text,
            "sources": [doc.page_content for doc in results]
        }

    except Exception as e:
        # Ако връзката с Google пропадне, сървърът няма да крашне с 500 грешка,
        # а ще ти върне точната причина в Swagger!
        return {
            "error": "Проблем при комуникацията с Gemini API",
            "details": str(e)
        }