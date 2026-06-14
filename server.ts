import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// High JSON body limit to support base64 images uploads
app.use(express.json({ limit: "15mb" }));

let aiClient: GoogleGenAI | null = null;

function getGeminiClient(): GoogleGenAI {
  if (!aiClient) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY is not defined in the environment secrets.");
    }
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

// -------------------------------------------------------------
// POST /api/predict-age
// -------------------------------------------------------------
app.post("/api/predict-age", async (req, res) => {
  try {
    const { image, mimeType } = req.body;

    if (!image || !mimeType) {
      return res.status(400).json({
        success: false,
        error: "Missing image payload or visual mimeType.",
      });
    }

    // Verify API Key
    if (!process.env.GEMINI_API_KEY) {
      return res.status(400).json({
        success: false,
        apiKeyMissing: true,
        error: "GEMINI_API_KEY environment variable is not defined. Please add your key in Settings > Secrets.",
      });
    }

    const ai = getGeminiClient();

    const imagePart = {
      inlineData: {
        mimeType: mimeType,
        data: image,
      },
    };

    const textPart = {
      text: "Analyze this portrait photo. Estimate the person's age, age range, facial cues, skin health vibe, and personality aura. Return the result in the specified structured JSON format. Be highly supportive, optimistic, and warm in comments. If no human face or person is found, set isPersonFound to false.",
    };

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: { parts: [imagePart, textPart] },
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            isPersonFound: {
              type: Type.BOOLEAN,
              description: "True if a clear human face/person is found in the photo, false if it is an object, landscape, animal, text, or blank.",
            },
            estimatedAge: {
              type: Type.INTEGER,
              description: "Best estimate integer age of the person.",
            },
            ageRange: {
              type: Type.STRING,
              description: "Estimated age range of the person (e.g., '20-25', '45-50', '3-7').",
            },
            confidence: {
              type: Type.INTEGER,
              description: "Confidence percentage of estimation (integer value from 0 to 100).",
            },
            genderEstimate: {
              type: Type.STRING,
              description: "Estimated gender based on visual attributes (e.g., 'Male', 'Female', 'Non-binary', 'Undetermined').",
            },
            facialFeatures: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: "Key noticeable facial highlights or cues (e.g., 'subtle smile lines', 'youthful skin tone', 'graying temples', 'refined glasses', 'neat beard'). Limit to 3-5 traits.",
            },
            skinAttributes: {
              type: Type.OBJECT,
              properties: {
                vitality: {
                  type: Type.STRING,
                  description: "Vitality level description (e.g., 'Radiant', 'Smooth/Hydrated', 'Sophisticated/Experienced', 'Vibrant').",
                },
                description: {
                  type: Type.STRING,
                  description: "Detailed feedback of the skin texture, tone brightness, or overall energetic trends visible.",
                },
              },
              required: ["vitality", "description"],
            },
            visualVibe: {
              type: Type.STRING,
              description: "A friendly style classification (e.g., 'Intellectual & Scholarly', 'Warm & Approachable', 'Artistic & Expressive', 'Energetic & Vibrant').",
            },
            comments: {
              type: Type.STRING,
              description: "A highly respectful, positive, encouraging and friendly comment about the person's expression or presence. Never be offensive.",
            },
          },
          required: [
            "isPersonFound",
            "estimatedAge",
            "ageRange",
            "confidence",
            "genderEstimate",
            "facialFeatures",
            "skinAttributes",
            "visualVibe",
            "comments",
          ],
        },
      },
    });

    const resultText = response.text ? response.text.trim() : "";
    if (!resultText) {
      throw new Error("No response string received from Gemini model.");
    }

    const predictionData = JSON.parse(resultText);
    return res.json({
      success: true,
      data: predictionData,
    });
  } catch (error: any) {
    console.error("Error predicting age from Gemini:", error);
    return res.status(500).json({
      success: false,
      error: error.message || "Internal Server Error during facial prediction.",
    });
  }
});

// -------------------------------------------------------------
// Serve static client assets or mount Vite Developer Server
// -------------------------------------------------------------
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server successfully initiated on http://0.0.0.0:${PORT}`);
  });
}

startServer();
