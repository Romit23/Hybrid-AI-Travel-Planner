# hybrid_chat.py
import json
import re
from typing import List
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import config

# -----------------------------
# Config
# -----------------------------
CHAT_MODEL = "openai/gpt-oss-120b"
TOP_K = 10  # Increased for better context
GRAPH_LIMIT = 15  # More graph connections

INDEX_NAME = config.PINECONE_INDEX_NAME

# -----------------------------
# Initialize clients
# -----------------------------
print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=config.GROQ_API_KEY
)
pc = Pinecone(api_key=config.PINECONE_API_KEY)

# Connect to Pinecone index
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Creating managed index: {INDEX_NAME}")
    pc.create_index(
        name=INDEX_NAME,
        dimension=config.PINECONE_VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east1-gcp")
    )

index = pc.Index(INDEX_NAME)

# Connect to Neo4j
driver = GraphDatabase.driver(
    config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
)

# Embedding cache to avoid recomputing
embedding_cache = {}

# -----------------------------
# Helper functions
# -----------------------------
def embed_text(text: str) -> List[float]:
    """Get embedding for a text string using Sentence Transformers with caching."""
    if text in embedding_cache:
        return embedding_cache[text]
    
    embedding = embedding_model.encode(text, show_progress_bar=False)
    embedding_list = embedding.tolist()
    embedding_cache[text] = embedding_list
    return embedding_list

def pinecone_query(query_text: str, top_k=TOP_K):
    """Query Pinecone index using embedding."""
    vec = embed_text(query_text)
    res = index.query(
        vector=vec,
        top_k=top_k,
        include_metadata=True,
        include_values=False
    )
    print(f"DEBUG: Pinecone retrieved {len(res['matches'])} results")
    return res["matches"]

def fetch_graph_context(node_ids: List[str]):
    """Fetch neighboring nodes from Neo4j with enhanced details."""
    facts = []
    node_details = {}
    
    with driver.session() as session:
        # First, get detailed info about the main nodes
        for nid in node_ids:
            q_main = """
                MATCH (n:Entity {id:$nid})
                RETURN n.id AS id, n.name AS name, n.type AS type, 
                       n.description AS description, n.city AS city,
                       n.region AS region, n.tags AS tags
            """
            result = session.run(q_main, nid=nid)
            for r in result:
                node_details[nid] = {
                    "id": r["id"],
                    "name": r["name"],
                    "type": r["type"],
                    "description": r["description"],
                    "city": r.get("city") or r.get("region", ""),
                    "tags": r.get("tags", [])
                }
        
        # Then get relationships
        for nid in node_ids:
            q = f"""
                MATCH (n:Entity {{id:$nid}})-[r]-(m:Entity)
                RETURN type(r) AS rel, m.id AS id, m.name AS name, 
                       m.type AS type, m.description AS description,
                       m.city AS city, m.region AS region
                LIMIT {GRAPH_LIMIT}
            """
            recs = session.run(q, nid=nid)
            for r in recs:
                facts.append({
                    "source": nid,
                    "rel": r["rel"],
                    "target_id": r["id"],
                    "target_name": r["name"],
                    "target_type": r["type"],
                    "target_desc": (r["description"] or "")[:500],
                    "target_location": r.get("city") or r.get("region", "")
                })
    
    print(f"DEBUG: Retrieved {len(node_details)} node details and {len(facts)} relationships")
    return node_details, facts

def search_summary(matches):
    """Summarize top matching nodes for better context."""
    cities = {}
    types = {}
    
    for m in matches:
        meta = m["metadata"]
        city = meta.get("city", "Unknown")
        node_type = meta.get("type", "Unknown")
        
        if city not in cities:
            cities[city] = []
        cities[city].append(meta.get("name", ""))
        
        if node_type not in types:
            types[node_type] = 0
        types[node_type] += 1
    
    summary = {
        "total_matches": len(matches),
        "cities": cities,
        "type_distribution": types,
        "top_location": max(cities.keys(), key=lambda k: len(cities[k])) if cities else "Unknown"
    }
    
    return summary

def format_response(text: str) -> str:
    """Format the response for better readability in terminal."""
    
    # Convert markdown bold (**text**) to uppercase
    text = re.sub(r'\*\*([^*]+)\*\*', lambda m: m.group(1).upper(), text)
    
    # Remove single asterisks used for emphasis
    text = re.sub(r'(?<!\*)\*(?!\*)', '', text)
    
    # Convert markdown headers (## text) to formatted headers
    text = re.sub(r'^##\s+(.+)$', lambda m: f"\n{'='*70}\n{m.group(1).upper()}\n{'='*70}", text, flags=re.MULTILINE)
    text = re.sub(r'^###\s+(.+)$', lambda m: f"\n{'-'*50}\n{m.group(1)}\n{'-'*50}", text, flags=re.MULTILINE)
    
    # Handle markdown tables - convert to simple formatted text
    lines = text.split('\n')
    formatted_lines = []
    in_table = False
    
    for i, line in enumerate(lines):
        # Detect table rows
        if '|' in line and line.count('|') >= 3:
            if not in_table:
                in_table = True
                formatted_lines.append('\n' + '-'*70)
            
            # Skip separator rows (|---|---|)
            if re.match(r'^\s*\|[\s\-:]+\|', line):
                continue
            
            # Format table row
            cells = [cell.strip() for cell in line.split('|')[1:-1]]
            if cells:
                # Header row
                if i > 0 and '---' in lines[i+1] if i+1 < len(lines) else False:
                    formatted_lines.append('  ' + ' | '.join(cells))
                    formatted_lines.append('  ' + '-'*60)
                else:
                    formatted_lines.append('  ' + ' → '.join(cells))
        else:
            if in_table:
                formatted_lines.append('-'*70 + '\n')
                in_table = False
            formatted_lines.append(line)
    
    if in_table:
        formatted_lines.append('-'*70)
    
    return '\n'.join(formatted_lines)

def build_prompt(user_query, pinecone_matches, node_details, graph_facts):
    """Build an enhanced prompt with chain-of-thought reasoning."""
    
    # Get search summary
    summary = search_summary(pinecone_matches)
    
    system = """You are an expert Vietnam travel assistant with deep knowledge of Vietnamese culture, geography, and tourism.

Your task is to create thoughtful, romantic, and practical travel itineraries. Follow this reasoning process:

1. **Analyze the request**: Understand what the user wants (duration, theme, preferences)
2. **Review the data**: Look at the places, connections, and context provided
3. **Think geographically**: Consider logical travel routes and distances
4. **Apply romantic lens**: Choose experiences that enhance romance and connection
5. **Create coherent flow**: Build day-by-day plans that feel natural and relaxed
6. **Add practical details**: Include timing, transitions, and helpful tips

Be conversational, enthusiastic, and detailed. Use the node IDs to reference specific places.

IMPORTANT: Avoid using markdown tables. Instead, use bullet points or numbered lists for itineraries."""

    # Build enhanced context
    vec_context = []
    for i, m in enumerate(pinecone_matches[:10], 1):
        meta = m["metadata"]
        score = m.get("score", 0)
        entry = (
            f"{i}. **{meta.get('name', 'Unknown')}** (ID: {m['id']})\n"
            f"   - Type: {meta.get('type', 'N/A')}\n"
            f"   - Location: {meta.get('city', 'N/A')}\n"
            f"   - Relevance: {score:.3f}"
        )
        if meta.get("tags"):
            entry += f"\n   - Tags: {', '.join(meta.get('tags', [])[:3])}"
        vec_context.append(entry)
    
    # Build node details section
    node_info = []
    for nid, details in list(node_details.items())[:8]:
        info = (
            f"**{details['name']}** (ID: {nid})\n"
            f"  Location: {details['city']}\n"
            f"  Type: {details['type']}\n"
            f"  Description: {details['description'][:300] if details['description'] else 'N/A'}"
        )
        node_info.append(info)
    
    # Build relationship context
    graph_context = []
    for f in graph_facts[:25]:
        ctx = (
            f"- {f['source']} connects to **{f['target_name']}** "
            f"({f['target_type']}) via '{f['rel']}' relationship"
        )
        if f.get('target_location'):
            ctx += f" in {f['target_location']}"
        graph_context.append(ctx)
    
    # Build summary context
    summary_text = (
        f"**Search Summary**:\n"
        f"- Found {summary['total_matches']} relevant places\n"
        f"- Primary location: {summary['top_location']}\n"
        f"- Place types: {', '.join([f'{k} ({v})' for k, v in list(summary['type_distribution'].items())[:5]])}"
    )

    prompt = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"""
**User Request**: {user_query}

{summary_text}

**Top Matching Places**:
{chr(10).join(vec_context)}

**Detailed Information About Key Places**:
{chr(10).join(node_info)}

**Connected Experiences & Relationships**:
{chr(10).join(graph_context[:20])}

**Your Task**:
Using the information above, create a detailed, romantic itinerary. Think through:
1. Which locations work best together geographically?
2. What creates the most romantic and memorable experience?
3. How can we pace the days to avoid rushing?
4. What local experiences add authenticity?

Provide a day-by-day itinerary using bullet points and numbered lists (NOT tables) with:
- Morning, afternoon, and evening activities
- Specific place recommendations (with node IDs)
- Romantic tips and local insights
- Practical advice (transportation, timing, reservations)

Make it feel like advice from a knowledgeable friend who loves Vietnam.
"""}
    ]
    return prompt

def call_chat(prompt_messages):
    """Call OpenAI ChatCompletion with increased token limit."""
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=prompt_messages,
        max_tokens=2000,  # Increased for detailed responses
        temperature=0.7,  # Slightly more creative
        top_p=0.9
    )
    return resp.choices[0].message.content

# -----------------------------
# Interactive chat
# -----------------------------
def interactive_chat():
    print("Hybrid travel assistant. Type 'exit' to quit.")
    while True:
        query = input("\nEnter your travel question: ").strip()
        if not query or query.lower() in ("exit","quit"):
            break

        # Get semantic matches from Pinecone
        matches = pinecone_query(query, top_k=TOP_K)
        
        # Get detailed graph context
        match_ids = [m["id"] for m in matches]
        node_details, graph_facts = fetch_graph_context(match_ids)
        
        # Build enhanced prompt
        prompt = build_prompt(query, matches, node_details, graph_facts)
        
        # Get answer
        answer = call_chat(prompt)
        
        # Format the response for better terminal display
        formatted_answer = format_response(answer)
        
        print("\n=== Assistant Answer ===\n")
        print(formatted_answer)
        print("\n=== End ===\n")

if __name__ == "__main__":
    interactive_chat()