import ollama

# ----------- config ---------
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = "llama3.1:8b"
dataset_path = "cat-facts.txt"

VECTOR_DB = [] 

def add_chunk_vector_db(chunk): 
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk).embeddings[0]
    VECTOR_DB.append((chunk, embedding))

def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(y ** 2 for y in b) ** 0.5
    return dot_product / (norm_a * norm_b)

def get_score(item):
    return item[1]

def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query).embeddings[0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        score = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, score)) 
    similarities.sort(key=get_score, reverse=True)
    return similarities[:top_n]

def main():
    # ------------ dataset load --------
    dataset = []
    with open(dataset_path, 'r') as file:
        dataset = file.readlines() 

    # ---------- building vector db -------------
    for i, chunk in enumerate(dataset): 
        add_chunk_vector_db(chunk)
        print(f'Added chunk {i+1}/{len(dataset)} to the database')

    # ---------- chat loop -------------
    print("\nRAG chatbot ready. Type 'exit' to quit.\n")

    while True:
        input_query = input('Ask me a question: ').strip()
        if input_query.lower() in ('exit', 'quit'):
            break

        retrieved_knowledge = retrieve(input_query)

        print('\nRetrieved knowledge:')
        for chunk, similarity in retrieved_knowledge:
            print(f'  (similarity: {similarity:.2f}) {chunk.strip()}')

        lines = []
        for chunk, _ in retrieved_knowledge:
            lines.append(' - ' + chunk.strip())
        context = '\n'.join(lines)

        instruction_prompt = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{context}
"""

        response = ollama.chat(
            model=LANGUAGE_MODEL,
            messages=[
                {'role': 'system', 'content': instruction_prompt},
                {'role': 'user',   'content': input_query},
            ],
            stream=True,
        )

        print('\nChatbot response:')
        for chunk in response:
            print(chunk['message']['content'], end='', flush=True)
        print('\n')


if __name__ == '__main__':
    main()