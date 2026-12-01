import json
import re
import faiss
import numpy as np
import requests
import asyncio
from sentence_transformers import SentenceTransformer
from channels.generic.websocket import AsyncWebsocketConsumer

# Load FAISS index
FAISS_INDEX_PATH = "faiss_transcription_index.bin"
index = faiss.read_index(FAISS_INDEX_PATH)

# Load the embedding model
MODEL_NAME = "BAAI/bge-large-en"
DEVICE = "mps"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)

# AI Model Endpoint
AI_MODEL_URL = "http://localhost:1234/v1/chat/completions"

# Load transcriptions
with open("transcription_output/transcription.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data.get("segments", [])]

class AIQueryConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        self.chat_history = []
        await self.accept()

    async def disconnect(self, close_code):
        pass

    # async def receive(self, text_data):
    #     try:
    #         data = json.loads(text_data)
    #         query = data.get("query", "")

    #         if not query:
    #             await self.send(json.dumps({"error": "Query is required"}))
    #             await self.close()
    #             return

    #         # Encode the query
    #         query_embedding = model.encode([query]).astype(np.float32)

    #         if query_embedding.ndim == 1:
    #             query_embedding = query_embedding.reshape(1, -1)

    #         relevant_context = self.retrieve_relevant_context(query_embedding)

    #         messages = [{"role": "system", "content": "You are an AI assistant. Answer only based on the provided information. If the provided information is unrelated to the user's question, say: 'This question is irrelevant to this video. Please ask a relevant question!'"}]
    #         if not relevant_context:
    #             payload = {"messages": messages, "stream": True}
    #             await self.fetch_ai_response(payload)

    #         if relevant_context:
    #             # Add structured chat history
    #             for item in relevant_context:
    #                 if isinstance(item, dict):  # Structured history (user-assistant pairs)
    #                     messages.append(item)
    #                 else:  # FAISS result (raw text)
    #                     messages.append({"role": "system", "content": item})

    #             # Always include the user query
    #             messages.append({"role": "user", "content": query})

    #             payload = {"messages": messages, "stream": True}
    #             self.chat_history.append({"role": "user", "content": query})

    #             await self.fetch_ai_response(payload)

    #     except Exception as e:
    #         await self.send(json.dumps({"error": str(e)}))
    #         await self.close()
    async def receive(self, text_data):
        try:
            data = json.loads(text_data)
            query = data.get("query", "")
            
            if self.is_full_summary_request(query):
                print("📋 Full summary requested!")

                messages = [{
                    "role": "system",
                    "content": "You are an AI assistant. Provide a detailed summary of the video based on the full transcript provided. Explain each major topic covered in detail."
                }]
                for chunk in texts:
                    messages.append({"role": "system", "content": chunk})

                # Finally, add user's actual request
                messages.append({"role": "user", "content": query})

                payload = {"messages": messages, "stream": True}
                self.chat_history.append({"role": "user", "content": query})

                await self.fetch_ai_response(payload)
                return  # important: don't continue to timestamp/FAISS logic after this

            if not query:
                await self.send(json.dumps({"error": "Query is required"}))
                await self.close()
                return

            # Check if query includes timestamps
            timestamp_context = self.extract_context_by_timestamps(query)

            messages = [{
                "role": "system",
                "content": "You are an AI assistant. Answer only based on the provided information. "
                           "If the provided information is unrelated to the user's question, say: "
                           "'This question is irrelevant to this video. Please ask a relevant question!'"
            }]

            if timestamp_context:
                print("🕰️ Timestamp-based context retrieved!")
                for item in timestamp_context:
                    messages.append({"role": "system", "content": item})
            else:
                # Fallback to semantic search
                print("🔍 Performing semantic search...")
                query_embedding = model.encode([query]).astype(np.float32)
                if query_embedding.ndim == 1:
                    query_embedding = query_embedding.reshape(1, -1)

                relevant_context = self.retrieve_relevant_context(query_embedding)

                if relevant_context:
                    for item in relevant_context:
                        if isinstance(item, dict):
                            messages.append(item)
                        else:
                            messages.append({"role": "system", "content": item})
                else:
                    payload = {"messages": messages, "stream": True}
                    await self.fetch_ai_response(payload)
                    return

            # Always include the user query
            messages.append({"role": "user", "content": query})

            payload = {"messages": messages, "stream": True}
            self.chat_history.append({"role": "user", "content": query})

            await self.fetch_ai_response(payload)

        except Exception as e:
            await self.send(json.dumps({"error": str(e)}))
            await self.close()

    def extract_context_by_timestamps(self, query):
        """
        If the query contains timestamps, extract relevant chunks based on timestamps.
        Example: "Explain between 00:01:00 and 00:03:30"
        """
        timestamp_pattern = r'(\d{1,2}:\d{2}(?::\d{2})?)'  # Matches formats like "00:01" or "00:01:30"
        matches = re.findall(timestamp_pattern, query)

        if len(matches) < 2:
            return None  # Need at least two timestamps (start and end)

        start_time = self.convert_timestamp_to_seconds(matches[0])
        end_time = self.convert_timestamp_to_seconds(matches[1])

        if start_time is None or end_time is None:
            return None

        relevant_chunks = []
        for item in data.get("segments", []):
            chunk_start = self.convert_timestamp_to_seconds(item.get("start"))
            chunk_end = self.convert_timestamp_to_seconds(item.get("end"))
            if chunk_start is None or chunk_end is None:
                continue

            if chunk_start >= start_time and chunk_end <= end_time:
                relevant_chunks.append(item.get("text", ""))

        if not relevant_chunks:
            return None

        return relevant_chunks
    
    def is_full_summary_request(self, query: str) -> bool:
        """
        Detect if user is asking for a full video summary or detailed explanation.
        """
        full_summary_patterns = [
            r"give me (a )?(full|complete|entire)? ?summary",
            r"explain (the )?entire video",
            r"(complete|full|entire) (explanation|overview)",
            r"(what is|tell me) (about )?this (entire|full) video"
        ]

        for pattern in full_summary_patterns:
            if re.search(pattern, query.lower()):
                return True

        return False

    def convert_timestamp_to_seconds(self, timestamp):
        if not timestamp:
            return None
        parts = timestamp.split(":")
        parts = [int(p) for p in parts]
        if len(parts) == 2:  # MM:SS
            minutes, seconds = parts
            return minutes * 60 + seconds
        elif len(parts) == 3:  # HH:MM:SS
            hours, minutes, seconds = parts
            return hours * 3600 + minutes * 60 + seconds
        else:
            return None
        
    def retrieve_relevant_context(self, query_embedding):
        """
        Retrieves relevant context from chat history and FAISS index with semantic reranking.
        """
        import re

        def cosine_similarity(a, b):
            a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
            b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
            return np.dot(a_norm, b_norm.T)

        def simple_keyword_overlap(query, texts):
            query_words = set(re.findall(r'\w+', query.lower()))
            scores = []
            for text in texts:
                text_words = set(re.findall(r'\w+', text.lower()))
                overlap = len(query_words & text_words)
                scores.append(overlap)
            return scores

        context = []

        # Step 1: Search from history
        history_pairs = [
            (self.chat_history[i]["content"], self.chat_history[i + 1]["content"])
            for i in range(len(self.chat_history) - 1)
        ]

        if history_pairs:
            history_user_queries = [q for q, a in history_pairs]
            assistant_responses = [a for q, a in history_pairs]

            history_answer_embeddings = model.encode(assistant_responses)
            similarities = cosine_similarity(history_answer_embeddings, query_embedding).flatten()

            relevant_indices = np.argsort(similarities)[::-1][:3]
            relevant_pairs = [
                (history_user_queries[i], assistant_responses[i])
                for i in relevant_indices
                if similarities[i] > 0.7
            ]

            if relevant_pairs:
                print("🔎 Found relevant history:")
                for q, a in relevant_pairs:
                    print(f"  - User: {q} | Assistant: {a[:100]}...")
                    context.append({"role": "user", "content": q})
                    context.append({"role": "assistant", "content": a})

        # Step 2: Search FAISS and rerank
        print("🔍 Searching FAISS index...")
        distances, indices = index.search(query_embedding.astype(np.float32), 20)

        retrieved_results = [texts[i] for i in indices[0] if i < len(texts) and i != -1]

        if retrieved_results:
            print("📚 Retrieved FAISS results (pre-reranking):")
            for res in retrieved_results:
                print(f"  - {res[:100]}...")

            # SEMANTIC RERANKING
            retrieved_embeddings = model.encode(retrieved_results, batch_size=8)
            semantic_similarities = cosine_similarity(retrieved_embeddings, query_embedding).flatten()

            reranked = sorted(
                zip(retrieved_results, semantic_similarities),
                key=lambda x: x[1],
                reverse=True
            )

            top_results = [text for text, sim in reranked[:5]]  # pick top-5 best matching

            print("🏆 Top reranked results:")
            for res in top_results:
                print(f"  - {res[:100]}...")

            context.extend(top_results)

        if not context:
            print("⚠️ No relevant history or FAISS context found.")

        return context
    # def retrieve_relevant_context(self, query_embedding):
    #     """
    #     Retrieves relevant context from chat history and FAISS index with semantic search and basic keyword reranking.
    #     """
    #     import re

    #     def cosine_similarity(a, b):
    #         a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    #         b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    #         return np.dot(a_norm, b_norm.T)

    #     def simple_keyword_overlap(query, texts):
    #         query_words = set(re.findall(r'\w+', query.lower()))
    #         scores = []
    #         for text in texts:
    #             text_words = set(re.findall(r'\w+', text.lower()))
    #             overlap = len(query_words & text_words)
    #             scores.append(overlap)
    #         return scores

    #     context = []

    #     # Step 1: Search from history
    #     history_pairs = [
    #         (self.chat_history[i]["content"], self.chat_history[i + 1]["content"])
    #         for i in range(len(self.chat_history) - 1)
    #     ]

    #     if history_pairs:
    #         history_user_queries = [q for q, a in history_pairs]
    #         assistant_responses = [a for q, a in history_pairs]

    #         history_answer_embeddings = model.encode(assistant_responses)
    #         similarities = cosine_similarity(history_answer_embeddings, query_embedding).flatten()

    #         relevant_indices = np.argsort(similarities)[::-1][:3]
    #         relevant_pairs = [
    #             (history_user_queries[i], assistant_responses[i])
    #             for i in relevant_indices
    #             if similarities[i] > 0.7
    #         ]

    #         if relevant_pairs:
    #             print("🔎 Found relevant history:")
    #             for q, a in relevant_pairs:
    #                 print(f"  - User: {q} | Assistant: {a[:100]}...")
    #                 context.append({"role": "user", "content": q})
    #                 context.append({"role": "assistant", "content": a})

    #     # Step 2: Search FAISS and rerank
    #     print("🔍 Searching FAISS index...")
    #     distances, indices = index.search(query_embedding.astype(np.float32), 20)  # retrieve more (top-20)

    #     retrieved_results = [texts[i] for i in indices[0] if i < len(texts) and i != -1]

    #     if retrieved_results:
    #         print("📚 Retrieved FAISS results (pre-reranking):")
    #         for res in retrieved_results:
    #             print(f"  - {res[:100]}...")

    #         keyword_scores = simple_keyword_overlap(data.get("query", ""), retrieved_results)

    #         # Sort based on keyword match + semantic distance (bonus points for overlap)
    #         combined_scores = [(i, keyword_scores[i] - distances[0][i]) for i in range(len(retrieved_results))]
    #         combined_scores.sort(key=lambda x: x[1], reverse=True)

    #         top_results = [retrieved_results[i] for i, _ in combined_scores[:5]]  # pick top-5 after reranking

    #         context.extend(top_results)

    #     if not context:
    #         print("⚠️ No relevant history or FAISS context found.")

    #     return context

    async def fetch_ai_response(self, payload):
        try:
            print(f"Payload: {payload}")
            # Check if only system and user message exist (i.e., no relevant context)
            if len(payload["messages"]) == 1:
                hardcoded_response = "No relevant context was found against this question."
                await self.send(hardcoded_response)
                await self.send("[DONE]")
                self.chat_history.append({"role": "assistant", "content": hardcoded_response})
                print(f"chat_history: {self.chat_history}")
                return

            response = await asyncio.to_thread(lambda: requests.post(AI_MODEL_URL, json=payload, stream=True))

            if response.status_code != 200:
                await self.send(json.dumps({"error": "Failed to get response from AI model"}))
                await self.close()
                return

            inside_think_tag = False
            buffer = ""
            assistant_reply = ""

            async def send_and_clear_buffer():
                nonlocal buffer, assistant_reply
                if buffer:
                    await self.send(buffer)
                    assistant_reply += buffer
                    buffer = ""

            def stream_lines():
                for line in response.iter_lines():
                    if line:
                        yield line

            for line in stream_lines():
                try:
                    json_str = line.decode("utf-8")
                    if json_str.startswith("data: "):
                        json_str = json_str[6:].strip()

                    chunk_data = json.loads(json_str)
                    content = chunk_data.get("choices", [{}])[0].get("delta", {}).get("content", "")

                    if "<think>" in content:
                        inside_think_tag = True
                        continue
                    if "</think>" in content:
                        inside_think_tag = False
                        continue
                    if inside_think_tag:
                        continue

                    if not buffer:
                        buffer = content
                    else:
                        if content.startswith(" "):
                            await send_and_clear_buffer()
                            buffer = content
                        else:
                            buffer += content

                    await self.send(buffer)
                    assistant_reply += buffer
                    buffer = ""
                    await asyncio.sleep(0)

                except json.JSONDecodeError:
                    continue

            await send_and_clear_buffer()
            await self.send("[DONE]")
            self.chat_history.append({"role": "assistant", "content": assistant_reply})
            print(f"chat_history: {self.chat_history}")

        except Exception as e:
            await self.send(json.dumps({"error": str(e)}))
            await self.close()