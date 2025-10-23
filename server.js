import express from "express";
import cors from "cors";
import "dotenv/config";
import { Groq } from "groq-sdk";
import multer from "multer";
import fs from "fs";
import { PDFParse } from "pdf-parse";
import { ChatPromptTemplate } from "@langchain/core/prompts";

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static("public")); // frontend files serve

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

// Multer setup for PDF uploads
const upload = multer({ dest: "uploads/" });

// Custom LLM class for Groq
class GroqLLM {
  async call({ input }) {
    const completion = await groq.chat.completions.create({
      messages: [{ role: "user", content: input }],
      model: "llama-3.3-70b-versatile",
      temperature: 1,
      max_completion_tokens: 1024,
      top_p: 1,
      stream: false
    });

    console.log("Groq completion:", completion);

    const choice = completion.choices?.[0];
    if (!choice) return "No answer returned by model.";

    if (choice.message?.content) return choice.message.content;
    if (choice.text) return choice.text;

    return "No valid text found in completion";
  }
}

// LangChain + Groq pipe (LCEL style)
const createChain = (pdfText) => {
  const prompt = ChatPromptTemplate.fromTemplate(
    "Answer question based on this PDF content:\n{pdf}\nQuestion: {question}"
  );
  const llm = new GroqLLM();
  return prompt.pipe(llm);
};

// Upload PDF endpoint
app.post("/upload", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    console.log("Uploaded file info:", req.file);

    const dataBuffer = fs.readFileSync(req.file.path);
    console.log("Buffer length:", dataBuffer.length);

    const parser = new PDFParse({ data: dataBuffer });
    const pdfData = await parser.getText();

    fs.unlinkSync(req.file.path);

    res.json({ text: pdfData.text });
  } catch (err) {
    console.error("Upload error:", err);
    res.status(500).json({ error: err.message });
  }
});

app.post("/ask", async (req, res) => {
  const { pdfText, question } = req.body;
  try {
    if (!pdfText) return res.status(400).json({ error: "No PDF text provided" });
    if (!question) return res.status(400).json({ error: "No question provided" });

    const llm = new GroqLLM();
    const prompt = `Answer question based on this PDF content:\n${pdfText}\nQuestion: ${question}`;
    const response = await llm.call({ input: prompt });

    res.json({ response }); // direct string
  } catch (err) {
    console.error("Ask error:", err);
    res.status(500).json({ error: err.message });
  }
});


const PORT = process.env.PORT || 4000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
