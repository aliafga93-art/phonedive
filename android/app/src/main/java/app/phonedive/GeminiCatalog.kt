package app.phonedive

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

enum class GeminiModelKind(val wire: String) {
    PLANNER("planner"),
    LIVE("live"),
    TTS("tts"),
    STT("stt");

    companion object {
        fun fromWire(value: String): GeminiModelKind =
            entries.firstOrNull { it.wire == value } ?: PLANNER
    }
}

enum class GeminiThinkingMode {
    NONE,
    BUDGET,
    LEVEL,
}

/** Metadata for one Google AI Studio / Gemini API model fetched dynamically or shipped as a curated preset. */
data class GeminiModelInfo(
    val id: String,
    val name: String,
    val kind: GeminiModelKind = GeminiModelKind.PLANNER,
    val inputTokenLimit: Int = 0,
    val outputTokenLimit: Int = 0,
    val description: String = "",
) {
    fun toJson(): JSONObject = JSONObject()
        .put("id", id)
        .put("name", name)
        .put("kind", kind.wire)
        .put("in", inputTokenLimit)
        .put("out", outputTokenLimit)
        .put("desc", description)

    companion object {
        fun fromJson(o: JSONObject): GeminiModelInfo? {
            val id = o.optString("id").trim()
            if (id.isEmpty()) return null
            return GeminiModelInfo(
                id = id,
                name = o.optString("name").ifBlank { id },
                kind = GeminiModelKind.fromWire(o.optString("kind")),
                inputTokenLimit = o.optInt("in", 0),
                outputTokenLimit = o.optInt("out", 0),
                description = o.optString("desc", ""),
            )
        }

        fun listFromJson(raw: String): List<GeminiModelInfo> {
            if (raw.isBlank()) return emptyList()
            val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
            return buildList {
                for (i in 0 until arr.length()) {
                    arr.optJSONObject(i)?.let(::fromJson)?.let(::add)
                }
            }
        }

        fun listToJson(list: List<GeminiModelInfo>): String =
            JSONArray().apply { list.forEach { put(it.toJson()) } }.toString()
    }
}

/** Speed-vs-reasoning presets for Gemini turn-based planning. */
enum class GeminiPreset(val modelId: String, val backupModelId: String) {
    FASTEST("gemini-3.8-flash", "gemini-2.5-flash"),
    AGENTIC("gemini-4-hydrogen", "gemini-3.8-flash"),
    BALANCED("gemini-4-carbon", "gemini-3.8-flash"),
    CAREFUL("gemini-4-neon", "gemini-4-carbon");

    companion object {
        fun matching(modelId: String): GeminiPreset? = entries.firstOrNull { it.modelId == modelId }
    }
}

/** Tracks Gemini planner request count and latency for quick diagnostics. */
object GeminiStats {
    @Volatile var requests: Int = 0
        private set
    @Volatile var totalMs: Long = 0L
        private set

    @Synchronized fun recordStep(durationMs: Long) {
        if (durationMs < 0) return
        requests += 1
        totalMs += durationMs
    }

    val avgStepSeconds: Double? get() = if (requests > 0) (totalMs / 1000.0) / requests else null

    @Synchronized fun reset() {
        requests = 0
        totalMs = 0L
    }
}

/** Per-model thinkingConfig & token-cap policy across Gemini 2.5, 3.x, 3.8, and 4.x generations. */
object GeminiCapabilities {
    fun thinkingModeFor(modelId: String): GeminiThinkingMode {
        val m = modelId.trim().lowercase(Locale.US)
        if (m.contains("tts") || m.contains("transcribe") || m.contains("embedding") || m.contains("imagen")) {
            return GeminiThinkingMode.NONE
        }
        return when {
            m.startsWith("gemini-4") -> GeminiThinkingMode.LEVEL
            m.startsWith("gemini-3") && !m.startsWith("gemini-3.8") -> GeminiThinkingMode.LEVEL
            else -> GeminiThinkingMode.BUDGET
        }
    }

    fun isLiveModelId(modelId: String): Boolean {
        val m = modelId.trim().lowercase(Locale.US)
        return m in setOf("gemini-live-1", "gemini-4-live", "gemini-3.8-live") ||
            (m.startsWith("gemini-") && m.contains("live") && !m.contains("transcribe"))
    }

    fun buildThinkingConfig(
        modelId: String,
        thinking: Boolean,
        overrideMode: GeminiThinkingMode? = null,
    ): JSONObject? {
        val mode = overrideMode ?: thinkingModeFor(modelId)
        val m = modelId.trim().lowercase(Locale.US)
        val isPro = m.contains("pro")
        return when (mode) {
            GeminiThinkingMode.NONE -> null
            GeminiThinkingMode.LEVEL -> {
                val lvl = when {
                    thinking && (isPro || m.startsWith("gemini-4-neon")) -> "MEDIUM"
                    thinking || isPro -> "LOW"
                    else -> "MINIMAL"
                }
                JSONObject()
                    .put("thinkingLevel", lvl)
                    .apply { if (thinking) put("includeThoughts", false) }
            }
            GeminiThinkingMode.BUDGET -> {
                val budget = if (thinking) 512 else if (isPro) 128 else 0
                JSONObject()
                    .put("thinkingBudget", budget)
                    .apply { if (thinking) put("includeThoughts", false) }
            }
        }
    }

    fun maxOutputTokens(modelId: String, thinking: Boolean): Int {
        val m = modelId.trim().lowercase(Locale.US)
        return when {
            thinking && (m.contains("pro") || m.startsWith("gemini-4-carbon") || m.startsWith("gemini-4-neon")) -> 2048
            thinking -> 1600
            else -> 700
        }
    }
}

/** Curated Gemini 4 / 3.8 / 2.5 presets + live catalog fetcher via `GET /v1beta/models`. */
object GeminiCatalog {
    const val DEFAULT_PLANNER_MODEL = "gemini-3.8-flash"
    const val DEFAULT_BACKUP_MODEL = "gemini-2.5-flash"
    const val DEFAULT_LIVE_MODEL = "gemini-live-1"
    const val DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
    const val DEFAULT_STT_MODEL = "gemini-transcribe-live-1"

    val curatedPlanner: List<GeminiModelInfo> = listOf(
        GeminiModelInfo("gemini-3.8-flash", "Gemini 3.8 Flash", GeminiModelKind.PLANNER, description = "Fast multimodal default"),
        GeminiModelInfo("gemini-4-hydrogen", "Gemini 4 Hydrogen", GeminiModelKind.PLANNER, description = "Gemini 4 fast agentic"),
        GeminiModelInfo("gemini-4-carbon", "Gemini 4 Carbon", GeminiModelKind.PLANNER, description = "Gemini 4 flagship reasoning"),
        GeminiModelInfo("gemini-4-neon", "Gemini 4 Neon", GeminiModelKind.PLANNER, description = "Gemini 4 deep reasoning"),
        GeminiModelInfo("gemini-3.1-pro", "Gemini 3.1 Pro", GeminiModelKind.PLANNER, description = "Pro-tier reasoning & UI understanding"),
        GeminiModelInfo("gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview", GeminiModelKind.PLANNER, description = "Preview Pro reasoning model"),
        GeminiModelInfo("gemini-2.5-flash", "Gemini 2.5 Flash", GeminiModelKind.PLANNER, description = "Fast low-cost fallback"),
        GeminiModelInfo("gemini-2.5-pro", "Gemini 2.5 Pro", GeminiModelKind.PLANNER, description = "Complex multi-step tasks"),
    )

    val curatedLive: List<GeminiModelInfo> = listOf(
        GeminiModelInfo("gemini-live-duplex-1", "Gemini Live Duplex 1", GeminiModelKind.LIVE, description = "Full-duplex parallel audio + vision"),
        GeminiModelInfo("gemini-4-live", "Gemini 4 Live", GeminiModelKind.LIVE, description = "Latest live voice + vision"),
        GeminiModelInfo("gemini-live-1", "Gemini Live 1", GeminiModelKind.LIVE, description = "Low-latency live default"),
        GeminiModelInfo("gemini-3.8-live", "Gemini 3.8 Live", GeminiModelKind.LIVE, description = "Gemini 3.8 bidirectional live"),
    )

    val curatedTts: List<GeminiModelInfo> = listOf(
        GeminiModelInfo("gemini-3.8-flash-tts", "Gemini 3.8 Flash TTS", GeminiModelKind.TTS, description = "Natural Arabic + English"),
        GeminiModelInfo("gemini-3.8-flash-lite-tts", "Gemini 3.8 Flash Lite TTS", GeminiModelKind.TTS, description = "Faster lighter voice"),
    )

    val curatedStt: List<GeminiModelInfo> = listOf(
        GeminiModelInfo("gemini-transcribe-live-1", "Gemini Transcribe Live 1", GeminiModelKind.STT, description = "Multilingual streaming STT"),
    )

    val curatedAll: List<GeminiModelInfo> = curatedPlanner + curatedLive + curatedTts + curatedStt

    private val curatedOrder: Map<String, Int> = curatedAll.withIndex().associate { it.value.id to it.index }

    private val excludedPlannerTokens = listOf(
        "embedding", "imagen", "veo", "aqa", "bison", "gecko", "robotics", "computer-use", "lyria"
    )

    /** Fetches every page from Google AI Studio's `GET /v1beta/models` endpoint using `x-goog-api-key`. */
    suspend fun fetchModels(apiKey: String): List<GeminiModelInfo> = withContext(Dispatchers.IO) {
        val trimmed = apiKey.trim()
        if (trimmed.isEmpty()) throw PlannerError("Missing Gemini API key")
        val merged = ArrayList<GeminiModelInfo>()
        var pageToken: String? = null
        var pages = 0
        do {
            val url = buildString {
                append("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200")
                if (!pageToken.isNullOrBlank()) append("&pageToken=").append(pageToken)
            }
            val req = Request.Builder()
                .url(url)
                .header("Accept", "application/json")
                .header("x-goog-api-key", trimmed)
                .build()
            val body = Http.auth.newCall(req).execute().use { res ->
                if (!res.isSuccessful) throw PlannerError("Gemini models HTTP ${res.code}")
                res.body?.string().orEmpty()
            }
            val (items, next) = parseModelsPage(body)
            merged += items
            pageToken = next
            pages++
        } while (!pageToken.isNullOrBlank() && pages < 5)
        mergeWithCurated(merged)
    }

    internal fun parseModelsPage(raw: String): Pair<List<GeminiModelInfo>, String?> {
        if (raw.isBlank()) return emptyList<GeminiModelInfo>() to null
        val root = runCatching { JSONObject(raw) }.getOrNull() ?: return emptyList<GeminiModelInfo>() to null
        val arr = root.optJSONArray("models") ?: return emptyList<GeminiModelInfo>() to null
        val out = ArrayList<GeminiModelInfo>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val rawName = o.optString("name").trim()
            val id = rawName.removePrefix("models/").trim()
            if (id.isEmpty()) continue
            val low = id.lowercase(Locale.US)
            if (!low.startsWith("gemini-")) continue
            val methods = o.optJSONArray("supportedGenerationMethods")
            val methodSet = HashSet<String>()
            if (methods != null) {
                for (j in 0 until methods.length()) {
                    methodSet.add(methods.optString(j))
                }
            }
            val displayName = o.optString("displayName").ifBlank { id }
            val inLimit = o.optInt("inputTokenLimit", 0)
            val outLimit = o.optInt("outputTokenLimit", 0)
            val desc = o.optString("description").replace(MULTI_SPACE, " ").trim().take(120)

            val kind = when {
                low.contains("transcribe") -> GeminiModelKind.STT
                low.contains("tts") -> GeminiModelKind.TTS
                "bidiGenerateContent" in methodSet || low.contains("live") -> GeminiModelKind.LIVE
                ("generateContent" in methodSet || "streamGenerateContent" in methodSet) &&
                    excludedPlannerTokens.none { it in low } -> GeminiModelKind.PLANNER
                else -> continue
            }
            out += GeminiModelInfo(id, displayName, kind, inLimit, outLimit, desc)
        }
        val next = root.optStringOrNull("nextPageToken")?.takeIf { it.isNotBlank() }
        return out to next
    }

    internal fun mergeWithCurated(fetched: List<GeminiModelInfo>): List<GeminiModelInfo> {
        val byKey = LinkedHashMap<String, GeminiModelInfo>()
        for (m in fetched) {
            byKey["${m.kind.wire}:${m.id}"] = m
        }
        for (m in curatedAll) {
            val k = "${m.kind.wire}:${m.id}"
            if (k !in byKey) byKey[k] = m
        }
        return byKey.values.sortedWith(
            compareBy<GeminiModelInfo> { curatedOrder[it.id] ?: Int.MAX_VALUE }
                .thenBy { it.kind.ordinal }
                .thenByDescending { it.id }
        )
    }

    fun modelsOf(cached: List<GeminiModelInfo>, kind: GeminiModelKind): List<GeminiModelInfo> {
        val filtered = cached.filter { it.kind == kind }
        if (filtered.isNotEmpty()) return filtered
        return when (kind) {
            GeminiModelKind.PLANNER -> curatedPlanner
            GeminiModelKind.LIVE -> curatedLive
            GeminiModelKind.TTS -> curatedTts
            GeminiModelKind.STT -> curatedStt
        }
    }

    fun formatTokenLimit(tokens: Int): String = when {
        tokens >= 1_000_000 -> "${tokens / 1_000_000}M"
        tokens >= 1_000 -> "${tokens / 1_000}K"
        tokens > 0 -> "$tokens"
        else -> ""
    }

    private val MULTI_SPACE = Regex("\\s+")
}
