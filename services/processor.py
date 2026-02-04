import os
import requests
import mimetypes
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure Google Gemini
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

def transcribe_audio(file_path: str) -> str:
    """
    Transcribes audio using Sarvam AI's saaras:v2.5 model.
    
    Args:
        file_path (str): Path to the audio file.
        
    Returns:
        str: The transcribed text.
        
    Raises:
        Exception: If the API call fails or API key is missing.
    """
    if not SARVAM_API_KEY:
        raise Exception("SARVAM_API_KEY is not set in environment variables.")

    url = "https://api.sarvam.ai/speech-to-text-translate"
    
    # Determine mime type
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        mime_type = 'audio/wav' # Default fallback
        
    payload = {
        'model': 'saaras:v2.5'
    }
    
    headers = {
        'api-subscription-key': SARVAM_API_KEY
    }
    
    try:
        with open(file_path, 'rb') as f:
            files = [
                ('file', (os.path.basename(file_path), f, mime_type))
            ]
            response = requests.post(url, headers=headers, data=payload, files=files)
            
        if response.status_code == 200:
            return response.json().get("transcript", "")
        else:
            raise Exception(f"Sarvam AI API Error ({response.status_code}): {response.text}")
            
    except FileNotFoundError:
        raise Exception(f"Audio file not found at: {file_path}")
    except Exception as e:
        raise Exception(f"Transcription failed: {str(e)}")


def process_transcript(transcript: str) -> str:
    """
    Cleans up the transcript and formats it into Cornell-style notes using Gemini 1.5 Pro.
    
    Args:
        transcript (str): The raw transcript text.
        
    Returns:
        str: The formatted Cornell notes.
    """
    if not GOOGLE_API_KEY:
        raise Exception("GOOGLE_API_KEY is not set in environment variables.")
        
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        
        prompt = f"""
        You are an expert academic assistant.
        Process the following transcript to create high-quality Cornell-style notes.
        
        Tasks:
        1.  **Technical Term Correction**: Correct any phonetic errors in technical terms. 
            - Examples to watch for: 'MOSFET', 'Signals', 'Convolution', 'Fourier', 'Impedance', 'Capacitance'.
            - Contextually correct other likely technical misinterpretations.
        2.  **Cornell Notes Format**:
            - **Cues/Keywords**: Key questions or terms on the left (simulated with a section).
            - **Notes**: Detailed points, definitions, and explanations on the right.
            - **Summary**: A brief summary at the bottom.
        
        Output the result in structured Markdown.
        
        Trace of the Transcript:
        {transcript}
        """
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        raise Exception(f"Gemini processing failed: {str(e)}")
