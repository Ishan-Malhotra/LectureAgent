import unittest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

# Mock env vars needed for main app startup
os.environ['SARVAM_API_KEY'] = 'dummy'
os.environ['GOOGLE_API_KEY'] = 'dummy'

from main import app

class TestMainEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        
    @patch('main.transcribe_audio')
    @patch('main.process_transcript')
    def test_upload_lecture_success(self, mock_process, mock_transcribe):
        # Setup mocks
        mock_transcribe.return_value = "Mocked Transcript"
        mock_process.return_value = "Mocked Notes"
        
        # Create a dummy file in memory
        file_content = b"fake audio content"
        files = {'file': ('test.wav', file_content, 'audio/wav')}
        
        response = self.client.post("/upload-lecture", files=files)
        
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "transcript": "Mocked Transcript",
            "notes": "Mocked Notes"
        })
        
        # Verify mocks were called
        mock_transcribe.assert_called_once()
        mock_process.assert_called_once_with("Mocked Transcript")
        
        # Verify temp file cleanup (indirectly, if file existed it would be cleaned)
        # We can spy on os.remove if needed, but the main logic is happy path here.

    @patch('main.transcribe_audio')
    def test_upload_lecture_error(self, mock_transcribe):
        # Setup mock to raise error
        mock_transcribe.side_effect = Exception("Transcription Failed")
        
        files = {'file': ('test.wav', b"content", 'audio/wav')}
        
        response = self.client.post("/upload-lecture", files=files)
        
        self.assertEqual(response.status_code, 500)
        self.assertIn("Transcription Failed", response.json()['detail'])

if __name__ == '__main__':
    unittest.main()
