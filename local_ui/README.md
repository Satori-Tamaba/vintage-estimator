# Локальный интерфейс

Установите проект и Streamlit из корня репозитория в PowerShell:

```powershell
python -m pip install -e "." "streamlit>=1.40"
```

Для оценки нужны `data/embeddings.npz` и `data/embeddings_metadata.csv`.
Если готового каталога нет, возьмите эти два файла у коллеги или соберите их
из CSV лотов и фотографий командой `python data_pipeline/build_embeddings.py`.
Подготовка исходных данных описана в [README проекта](../README.md#запуск).

Запустите интерфейс:

```powershell
python -m streamlit run local_ui/app.py --server.address 127.0.0.1
```

Откройте [http://127.0.0.1:8501](http://127.0.0.1:8501), загрузите фото и нажмите «Оценить фото».
Путь к другому каталогу можно задать переменной `VINTAGE_CATALOG_DIR` перед запуском.
После замены файлов каталога перезапустите Streamlit.
