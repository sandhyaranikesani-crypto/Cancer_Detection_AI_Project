@app.route('/')
def home():
    return """
    <h2>Cancer Detection AI</h2>
    <p>API is running</p>
    <p>Use /api/v1/health to test</p>
    """