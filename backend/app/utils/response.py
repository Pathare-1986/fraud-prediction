def success_response(message: str, data: dict = None):
    resp = {"success": True, "message": message}
    if data:
        resp["data"] = data
    return resp
