# 📚 EMSI Chatbot API Documentation

This API supports the EMSI Chatbot, providing a RAG-based question-answering service. It is built with **FastAPI** and is consumable by any HTTP client, including Flutter mobile applications.

## 🔗 Base URL
- **Localhost (Emulator)**: `http://10.0.2.2:3000` (Android Emulator default for host localhost)
- **Localhost (Web/iOS)**: `http://localhost:3000`
- **Physical Device**: `http://<YOUR_PC_IP_ADDRESS>:3000` (Ensure PC and Phone are on the same WiFi)

---

## 🛠️ Endpoints

### 1. Health Check
Checks if the API is running correctly.

- **URL**: `/health`
- **Method**: `GET`
- **Response**:
  ```json
  {
    "status": "healthy"
  }
  ```

### 2. Chat Query
Submit a question to the RAG chatbot and get a generated response.

- **URL**: `/chat`
- **Method**: `POST`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
  ```json
  {
    "query": "What are the engineering majors at EMSI?",
    "temperature": 0.3,
    "top_p": 0.85,
    "top_k": 40
  }
  ```
  - `query` (required): The user's question.
  - `temperature`: Creativity (0.0 - 1.0).
  - `top_p`: Nucleus sampling.
  - `top_k`: Top-k sampling.

- **Success Response (200 OK)**:
  ```json
  {
    "response": "EMSI offers several engineering majors including Computer Science, Civil Engineering..."
  }
  ```

---

## 📱 Flutter Integration (Dart)

To use this API in Flutter, use the `http` package.

### 1. Add Dependency
Add this to your `pubspec.yaml`:
```yaml
dependencies:
  http: ^1.2.0
```

### 2. Implementation Example

Create a file `chatbot_service.dart`:

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;

class ChatbotService {
  // Use 10.0.2.2 for Android Emulator, localhost for iOS simulator
  static const String baseUrl = "http://10.0.2.2:3000"; 
  
  Future<String> askQuestion(String query) async {
    final url = Uri.parse('$baseUrl/chat');
    
    try {
      final response = await http.post(
        url,
        headers: {
          'Content-Type': 'application/json',
        },
        body: jsonEncode({
          'query': query,
          'temperature': 0.3,
          'top_p': 0.85,
          'top_k': 40
        }),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return data['response'];
      } else {
        throw Exception('Failed to get answer: ${response.statusCode}');
      }
    } catch (e) {
      throw Exception('Connection error: $e');
    }
  }
  
  Future<bool> checkHealth() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/health'));
      return response.statusCode == 200;
    } catch (e) {
      return false;
    }
  }
}
```

### 3. Usage in Widget

```dart
void _handleSend() async {
  final service = ChatbotService();
  try {
    String answer = await service.askQuestion("What is EMSI?");
    print("Answer: $answer");
  } catch (e) {
    print("Error: $e");
  }
}
```
