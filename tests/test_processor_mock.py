import unittest
from unittest.mock import patch, MagicMock
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

# Set dummy env vars BEFORE importing module if they are loaded at module level
os.environ['SARVAM_API_KEY'] = 'dummy_sarvam_key'
os.environ['GOOGLE_API_KEY'] = 'dummy_google_key'

from services import processor

class TestProcessor(unittest.TestCase):
    
    @patch('services.processor.requests.post')
    def test_transcribe_audio_success(self, mock_post):
        # Setup mock response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"transcript": "Hello World"}
        mock_post.return_value = mock_response
        
        # Create a dummy file to read
        with open('test_audio.wav', 'wb') as f:
            f.write(b'audio content')
            
        try:
            transcript = processor.transcribe_audio('test_audio.wav')
            self.assertEqual(transcript, "Hello World")
            
            # Verify call args
            args, kwargs = mock_post.call_args
            self.assertEqual(kwargs['data']['model'], 'saaras:v2.5')
            self.assertIn('api-subscription-key', kwargs['headers'])
            
        finally:
            if os.path.exists('test_audio.wav'):
                os.remove('test_audio.wav')

    @patch('services.processor.genai.GenerativeModel')
    def test_process_transcript_success(self, MockModel):
        # Setup mock
        mock_model_instance = MockModel.return_value
        mock_response = MagicMock()
        mock_response.text = "# Cornell Notes\n..."
        mock_model_instance.generate_content.return_value = mock_response
        
        result = processor.process_transcript("Raw transcript")
        self.assertEqual(result, "# Cornell Notes\n...")
        
        # Verify call
        mock_model_instance.generate_content.assert_called_once()
        args, _ = mock_model_instance.generate_content.call_args
        self.assertIn("Raw transcript", args[0])

if __name__ == '__main__':
    unittest.main()
