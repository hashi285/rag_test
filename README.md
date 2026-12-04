# Streamlit Cloud 배포

PDF의 GitHub → Streamlit Cloud 배포 흐름에 맞춘 챗봇 화면입니다. 화면은 Streamlit Cloud에서 열리고, 답변은 PC에서 실행 중인 Ollama/LangServe 서버가 생성합니다.

## GitHub 저장소 파일

- `rag_test3.py`
- `requirements.txt`
- `.gitignore`

## Streamlit Cloud 설정

1. GitHub 저장소를 만들고 위 파일을 저장소에 올립니다.
2. Streamlit Community Cloud에서 GitHub 저장소, `main` 브랜치, `rag_test3.py`를 선택해 앱을 배포합니다.
3. 배포 설정의 Advanced settings에서 Python 3.11을 선택합니다.
4. Secrets에 아래 설정을 넣습니다. `LANGSERVE_URL` 값은 ngrok이 현재 8000번 포트에 발급한 HTTPS 주소로 바꿉니다.

```toml
LANGSERVE_URL = "https://<현재-8000번-포트-ngrok-도메인>/llm"
```

## 실행 조건

Streamlit Cloud 앱이 답변하려면 사용자의 PC에서 Ollama, LangServe(8000번), ngrok(8000번)이 계속 실행 중이어야 합니다. ngrok 주소가 바뀌면 Streamlit Cloud Secrets의 `LANGSERVE_URL`도 새 주소로 바꿔야 합니다. 문서 업로드와 임베딩은 Streamlit Cloud에서 처리합니다.

`.streamlit/secrets.toml`과 `.env`는 `.gitignore`에 포함되어 있어 저장소에 올리지 않습니다.
