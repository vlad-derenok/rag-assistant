# BMW RAG Assistant

## Project launch

pip install -r requirements.txt

Create a .env file in the root of the project and add the OpenAI key

python -m uvicorn main:app --reload

## API endpoints

/init ** Initializing RAG data
/ask ** Model question

## Web interface

python -m ui.gradio_ui ** The interface will be available at: http://127.0.0.1:7860
