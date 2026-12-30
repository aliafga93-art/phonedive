package app.phonedive

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GeminiCatalogTest {
    @Test fun thinkingModeMatchesGeminiGenerations() {
        assertEquals(GeminiThinkingMode.LEVEL, GeminiCapabilities.thinkingModeFor("gemini-4-hydrogen"))
        assertEquals(GeminiThinkingMode.LEVEL, GeminiCapabilities.thinkingModeFor("gemini-4-carbon"))
        assertEquals(GeminiThinkingMode.LEVEL, GeminiCapabilities.thinkingModeFor("gemini-4-neon"))
        assertEquals(GeminiThinkingMode.BUDGET, GeminiCapabilities.thinkingModeFor("gemini-3.8-flash"))
        assertEquals(GeminiThinkingMode.BUDGET, GeminiCapabilities.thinkingModeFor("gemini-2.5-flash"))
        assertEquals(GeminiThinkingMode.BUDGET, GeminiCapabilities.thinkingModeFor("gemini-2.5-pro"))
        assertEquals(GeminiThinkingMode.NONE, GeminiCapabilities.thinkingModeFor("gemini-3.8-flash-tts"))
        assertEquals(GeminiThinkingMode.NONE, GeminiCapabilities.thinkingModeFor("gemini-transcribe-live-1"))
    }

    @Test fun thinkingConfigUsesLevelOrSafeBudget() {
        val g4Fast = GeminiCapabilities.buildThinkingConfig("gemini-4-hydrogen", thinking = false)!!
        assertEquals("MINIMAL", g4Fast.getString("thinkingLevel"))
        val g4Think = GeminiCapabilities.buildThinkingConfig("gemini-4-neon", thinking = true)!!
        assertEquals("MEDIUM", g4Think.getString("thinkingLevel"))
        assertFalse(g4Think.getBoolean("includeThoughts"))
        val pro31Fast = GeminiCapabilities.buildThinkingConfig("gemini-3.1-pro", thinking = false)!!
        assertEquals("LOW", pro31Fast.getString("thinkingLevel"))
        val pro31Think = GeminiCapabilities.buildThinkingConfig("gemini-3.1-pro", thinking = true)!!
        assertEquals("MEDIUM", pro31Think.getString("thinkingLevel"))

        val proFast = GeminiCapabilities.buildThinkingConfig("gemini-2.5-pro", thinking = false)!!
        assertEquals(128, proFast.getInt("thinkingBudget"))
        val flashFast = GeminiCapabilities.buildThinkingConfig("gemini-2.5-flash", thinking = false)!!
        assertEquals(0, flashFast.getInt("thinkingBudget"))
        val flashThink = GeminiCapabilities.buildThinkingConfig("gemini-3.8-flash", thinking = true)!!
        assertEquals(512, flashThink.getInt("thinkingBudget"))
        assertNull(GeminiCapabilities.buildThinkingConfig("gemini-3.8-flash-tts", thinking = true))
    }

    @Test fun liveModelIdDetectionCoversCurrentAndFutureModels() {
        assertTrue(GeminiCapabilities.isLiveModelId("gemini-live-1"))
        assertTrue(GeminiCapabilities.isLiveModelId("gemini-live-duplex-1"))
        assertTrue(GeminiCapabilities.isLiveModelId("gemini-4-live"))
        assertTrue(GeminiCapabilities.isLiveModelId("gemini-3.8-live"))
        assertTrue(GeminiCapabilities.isLiveModelId("gemini-4.5-live-preview"))
        assertFalse(GeminiCapabilities.isLiveModelId("gemini-transcribe-live-1"))
        assertFalse(GeminiCapabilities.isLiveModelId("unknown"))
        assertEquals("LOW", LiveReasoning.level("gemini-3.8-live", "LOW"))
        assertEquals("MINIMAL", LiveReasoning.level("unknown", "LOW"))
    }

    @Test fun parseModelsPageClassifiesPlannerLiveTtsSttAndFiltersNoise() {
        val raw = """
        {
          "models": [
            {
              "name": "models/gemini-4-hydrogen",
              "displayName": "Gemini 4 Hydrogen",
              "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
              "inputTokenLimit": 1000000,
              "outputTokenLimit": 65536,
              "description": "Fast   agentic model"
            },
            {
              "name": "models/gemini-4.5-live",
              "displayName": "Gemini 4.5 Live",
              "supportedGenerationMethods": ["bidiGenerateContent"]
            },
            {
              "name": "models/gemini-3.8-flash-lite-tts",
              "displayName": "Gemini 3.8 Flash Lite TTS",
              "supportedGenerationMethods": ["generateContent"]
            },
            {
              "name": "models/gemini-transcribe-live-1",
              "displayName": "Gemini Transcribe Live 1",
              "supportedGenerationMethods": ["bidiGenerateContent"]
            },
            {
              "name": "models/text-embedding-004",
              "displayName": "Embedding",
              "supportedGenerationMethods": ["embedContent"]
            },
            {
              "name": "models/gemini-robotics-er-1.5",
              "displayName": "Robotics",
              "supportedGenerationMethods": ["generateContent"]
            }
          ],
          "nextPageToken": "page2"
        }
        """.trimIndent()

        val (parsed, next) = GeminiCatalog.parseModelsPage(raw)
        assertEquals("page2", next)
        assertEquals(4, parsed.size)
        assertEquals(GeminiModelKind.PLANNER, parsed[0].kind)
        assertEquals("Fast agentic model", parsed[0].description)
        assertEquals(GeminiModelKind.LIVE, parsed[1].kind)
        assertEquals(GeminiModelKind.TTS, parsed[2].kind)
        assertEquals(GeminiModelKind.STT, parsed[3].kind)
    }

    @Test fun modelJsonRoundTripAndMergeWithCurated() {
        val custom = listOf(
            GeminiModelInfo("gemini-5-alpha", "Gemini 5 Alpha", GeminiModelKind.PLANNER, 2_000_000, 64_000, "Future test"),
        )
        val decoded = GeminiModelInfo.listFromJson(GeminiModelInfo.listToJson(custom))
        assertEquals(custom, decoded)
        val merged = GeminiCatalog.mergeWithCurated(custom)
        assertTrue(merged.any { it.id == "gemini-5-alpha" })
        assertTrue(merged.any { it.id == "gemini-3.8-flash" })
        assertTrue(merged.any { it.id == "gemini-4-live" })
        assertTrue(merged.any { it.id == "gemini-3.8-flash-tts" })
        assertEquals("2M", GeminiCatalog.formatTokenLimit(2_000_000))
        assertEquals("128K", GeminiCatalog.formatTokenLimit(128_000))
    }
}
