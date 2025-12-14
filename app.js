require('dotenv').config();

const express = require('express');
const session = require('express-session');
const OpenAI = require('openai');
const multer = require('multer');
const cosineSimilarity = require('compute-cosine-similarity');

if (!process.env.N8N_WEBHOOK_URL) {
  console.warn('WARNING: N8N_WEBHOOK_URL is not defined in .env');
}

const app = express();
const PORT = process.env.PORT || 3000;

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const upload = multer({ storage: multer.memoryStorage() });

global.vectorStore = [];

app.use(express.urlencoded({ extended: true }));
app.use(express.json());
app.use(express.static('public'));
app.set('view engine', 'ejs');

app.use(
  session({
    secret: process.env.SESSION_SECRET || 'secret',
    resave: false,
    saveUninitialized: true,
  })
);

app.use((req, res, next) => {
  if (!req.session.chatHistory) req.session.chatHistory = [];
  next();
});

function chunkText(text, chunkSize = 1000, overlap = 200) {
  const chunks = [];
  for (let i = 0; i < text.length; i += chunkSize - overlap) {
    chunks.push(text.slice(i, i + chunkSize));
  }
  return chunks;
}

async function getEmbedding(text) {
  const response = await openai.embeddings.create({
    model: 'text-embedding-3-small',
    input: text,
  });
  return response.data[0].embedding;
}

function retrieveRelevantChunks(queryVector, store, topK = 3) {
  const scoredChunks = store.map((item) => ({
    ...item,
    score: cosineSimilarity(queryVector, item.vector),
  }));
  return scoredChunks.sort((a, b) => b.score - a.score).slice(0, topK);
}

app.get('/', (req, res) => {
  res.render('index', {
    messages: req.session.chatHistory,
    isFileUploaded: global.vectorStore.length > 0,
    error: null,
  });
});

app.post('/upload', upload.single('document'), async (req, res) => {
  try {
    if (!req.file) throw new Error('Please select a file first.');

    console.log('1. File received:', req.file.originalname);

    const text = req.file.buffer.toString('utf-8');
    if (!text || text.trim().length === 0) throw new Error('File is empty.');

    console.log('2. Text extracted. Length:', text.length);
    const chunks = chunkText(text);

    console.log(`3. Generating Embeddings for ${chunks.length} chunks...`);
    const newVectors = [];

    for (const chunk of chunks) {
      const vector = await getEmbedding(chunk);
      newVectors.push({ content: chunk, vector });
    }

    global.vectorStore = newVectors;
    console.log(`4. Success! stored ${global.vectorStore.length} vectors in RAM.`);

    req.session.chatHistory.push({
      role: 'system',
      content: `I have read your text file (${req.file.originalname}). Ask me anything about it.`,
    });

    res.redirect('/');
  } catch (error) {
    console.error('Upload Error:', error);
    res.render('index', {
      messages: req.session.chatHistory,
      isFileUploaded: false,
      error: 'Error processing file: ' + error.message,
    });
  }
});

app.post('/chat', async (req, res) => {
  try {
    const { message } = req.body;
    if (!message || message.trim() === '') return res.redirect('/');

    req.session.chatHistory.push({ role: 'user', content: message.trim() });

    let context = '';
    if (global.vectorStore && global.vectorStore.length > 0) {
      console.log('Searching file for context...');
      try {
        const queryVector = await getEmbedding(message);
        const relevantChunks = retrieveRelevantChunks(queryVector, global.vectorStore);
        context = relevantChunks.map((c) => c.content).join('\n\n---\n\n');
        console.log('Context found!');
      } catch (err) {
        console.error('Retrieval failed:', err);
      }
    }

    if (!process.env.N8N_WEBHOOK_URL) throw new Error('N8N_WEBHOOK_URL is not defined');

    console.log('Sending to n8n...', process.env.N8N_WEBHOOK_URL);

    const n8nResponse = await fetch(process.env.N8N_WEBHOOK_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        context,
      }),
    });

    if (!n8nResponse.ok) {
      throw new Error(`n8n Status: ${n8nResponse.status}`);
    }

    const data = await n8nResponse.json();
    const assistantMessage = data.reply || "Sorry, I couldn't get a response.";

    req.session.chatHistory.push({
      role: 'assistant',
      content: assistantMessage,
    });

    req.session.save(() => res.redirect('/'));
  } catch (error) {
    console.error('Chat Error:', error);
    res.render('index', {
      messages: req.session.chatHistory,
      isFileUploaded: global.vectorStore.length > 0,
      error: 'Error: ' + error.message,
    });
  }
});

app.post('/clear', (req, res) => {
  req.session.chatHistory = [];
  global.vectorStore = [];
  res.redirect('/');
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
