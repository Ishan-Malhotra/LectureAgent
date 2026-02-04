import os
from fastapi import FastAPI
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Retrieve API keys
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure Google Gemini
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

@app.get("/")
async def root():
    return {"message": "Welcome to the LectureAgent Backend"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "sarvam_key_present": bool(SARVAM_API_KEY),
        "google_key_present": bool(GOOGLE_API_KEY)
    }

from fastapi import UploadFile, File, HTTPException
import shutil
from services.processor import transcribe_audio, process_transcript

@app.post("/upload-lecture")
async def upload_lecture(file: UploadFile = File(...)):
    temp_dir = "temp_files"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, file.filename)
    
    try:
        # Save uploaded file momentarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Transcribe
        transcript = transcribe_audio(temp_file_path)
        
        # Process into notes
        notes = process_transcript(transcript)
        
        return {
            "transcript": transcript,
            "notes": notes
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Clean up
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
