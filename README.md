# Vietnam Hybrid Travel Assistant

A sophisticated travel recommendation system combining **vector search** (Pinecone), **knowledge graphs** (Neo4j), and **LLMs** (Groq) to provide personalized, context-aware travel itineraries for Vietnam.

## Features

- **Hybrid Search Architecture**: Combines semantic search with graph-based relationship discovery
- **Local Embeddings**: Uses Sentence Transformers for free, offline embedding generation
- **Rich Context**: Leverages both vector similarity and knowledge graph connections
- **Intelligent Responses**: Chain-of-thought prompting for coherent, detailed itineraries
- **Optimized Performance**: Includes embedding caching and efficient batch processing
- **Clean Formatting**: Terminal-friendly output with proper text formatting

## Architecture

```
User Query
    ↓
[Sentence Transformers] → Embedding (384-dim)
    ↓
[Pinecone Vector DB] → Top-K Semantic Matches
    ↓
[Neo4j Graph DB] → Related Entities & Relationships
    ↓
[Enhanced Context Builder] → Structured Prompt
    ↓
[Groq LLM] → Generated Itinerary
    ↓
[Response Formatter] → Clean Terminal Output
```

## Prerequisites

- Python 3.8+
- Pinecone account (free tier available)
- Neo4j database (Aura free tier or local instance)
- Groq API key (free tier available)

## Setup Instructions

### 1. Clone and Navigate to Project

```bash
cd hybrid_chat
```

### 2. Create Virtual Environment

**Windows (CMD):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Replace with actual APIs in `config.py` file in the project root:

```python
# config.py

# Groq API Configuration
GROQ_API_KEY = "your-groq-api-key-here"

# Pinecone Configuration
PINECONE_API_KEY = "your-pinecone-api-key-here"
PINECONE_INDEX_NAME = "hybrid-chat"
PINECONE_VECTOR_DIM = 384  # for all-MiniLM-L6-v2

# Neo4j Configuration
NEO4J_URI = "bolt://localhost:7687"  # or your Neo4j Aura URI
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "your-neo4j-password"
```

**Get your API keys:**
- **Groq**: https://console.groq.com/keys
- **Pinecone**: https://app.pinecone.io/
- **Neo4j Aura**: https://console.neo4j.io/

### 5. Prepare Your Data

Ensure you have `vietnam_travel_dataset.json` in the project root.


### 6. Upload Data to Pinecone

```bash
python pinecone_upload.py
```

This will:
- Load the embedding model (all-MiniLM-L6-v2)
- Generate embeddings for all travel locations
- Create/connect to Pinecone index
- Upload vectors in batches with metadata

### 7. Run the Chat Assistant

```bash
python hybrid_chat.py
```

## Usage Examples

### Example 1: Romantic Itinerary
```
Enter your travel question: create a romantic 4 day itinerary for Vietnam

```

### Example 2: Specific City Query Itinerary
```
Enter your travel question: what are the best cultural activities in Hanoi?

```

### Example 3: Food Exploration Itinerary
```
Enter your travel question: where can I find authentic Vietnamese street food in Saigon?

```

## 🎯 Key Improvements Implemented

### 1. **Local Embedding Generation**
- **Problem**: Original implementation used Groq API with non-existent embedding model
- **Solution**: Integrated Sentence Transformers (all-MiniLM-L6-v2)
- **Benefits**: Free, fast, offline capability, no API quota limits

### 2. **Embedding Cache**
- **Implementation**: In-memory dictionary cache for query embeddings
- **Impact**: Prevents recomputation for repeated/similar queries
- **Performance**: ~50ms → ~1ms for cached embeddings

### 3. **Enhanced Graph Context**
- **Added**: Detailed node information retrieval
- **Fetches**: Node descriptions, types, locations, and tags
- **Result**: Richer context for LLM reasoning

### 4. **Search Summary Function**
- **Analyzes**: Distribution of results by city and type
- **Provides**: High-level context about search results
- **Helps LLM**: Understand geographical and categorical patterns

### 5. **Chain-of-Thought Prompting**
- **Structure**: Guides LLM through explicit reasoning steps
- **Includes**: 
  - Analyze request
  - Review data
  - Think geographically
  - Apply thematic lens
  - Create coherent flow
  - Add practical details
- **Impact**: More coherent, well-reasoned responses

### 6. **Response Formatting**
- **Converts**: Markdown to terminal-friendly format
- **Handles**: Bold text, headers, tables, lists
- **Result**: Clean, readable output without markdown artifacts

### 7. **Increased Context Window**
- **Token limit**: 600 → 2000 tokens
- **Temperature**: 0.2 → 0.7 (more creative)
- **Top-K results**: 5 → 10 (broader context)
- **Graph limit**: 10 → 15 (more relationships)

**Note**:`PINECONE_VECTOR_DIM` should be set to 384 in config.py to match our embedding model's dimension.If you want to change the model , modify the vector dimension accordingly.


## 📁 Project Structure

```
hybrid_chat/
├── venv/                      # create your virtual environment
├── config.py                  # API keys and configuration
├── vietnam_travel_dataset.json # Travel data
├── load_to_neo4j.py           # For loading graph data
├── visualize_graph.py         # For visualizing the Neo4j graph
├── pinecone_upload.py         # Data upload script
├── hybrid_chat.py             # Main chat application
├── requirements.txt           # Python dependencies
└── README.md                  # Documentation
```

## 📝 License

This project is for educational purposes. Please ensure you comply with the terms of service for:
- Groq API
- Pinecone
- Neo4j
- Sentence Transformers (Apache 2.0)

