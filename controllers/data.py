from fastapi_controllers import Controller, post
from services.db.rag_data import RAGData


class DataController(Controller):

    def __init__(self):
        self.rag_data = RAGData()

    @post("/init")
    async def init_data(self):
        try:
            result = self.rag_data.init_data()
            return {
                "status": "ok",
                "details": result,
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
