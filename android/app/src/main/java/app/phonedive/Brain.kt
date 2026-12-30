package app.phonedive

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import kotlin.coroutines.coroutineContext

class Turn(val task: String, val system: String, val text: String, val image: String?, val thinking: Boolean = false)

class PlannerError(message: String) : Exception(message)

/** Unified streaming planner interface backed by OkHttp 5.5.1 warm TLS connection pools. */
interface Planner {
    val name: String
    suspend fun stream(turn: Turn, onText: (String) -> Unit)
    suspend fun warm(system: String) {}
    suspend fun end(task: String) {}
}

internal fun JSONObject.optStringOrNull(key: String): String? =
    if (isNull(key)) null else opt(key) as? String

internal fun extractChatDeltaContent(sseJson: String): String? = runCatching {
    JSONObject(sseJson).optJSONArray("choices")?.optJSONObject(0)
        ?.optJSONObject("delta")?.optStringOrNull("content")
}.getOrNull()

private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()

private suspend fun executeCancellable(call: Call, handle: suspend (okhttp3.Response) -> Unit) =
    withContext(Dispatchers.IO) {
        val reg = coroutineContext.job.invokeOnCompletion { runCatching { call.cancel() } }
        try {
            call.execute().use { res -> handle(res) }
        } finally {
            reg.dispose()
        }
    }

/**
 * 1. Official ChatGPT Subscription Planner (OpenAI SIWC -> Responses API `POST /v1/responses`).
 * `store: false`, `stream: true`, with the reasoning level that the user chose for the model.
 */
class ChatGptPlanner(
    private val auth: ChatGptAuth,
    private val model: String,
    private val effort: String,
) : Planner {
    override val name = "chatgpt:$model:$effort"

    override suspend fun warm(system: String) {
        Http.warmHost("https://api.openai.com/")
    }

    override suspend fun stream(turn: Turn, onText: (String) -> Unit) {
        val token = auth.bearerToken()
        val content = JSONArray().put(JSONObject().put("type", "input_text").put("text", turn.text))
        turn.image?.let {
            content.put(JSONObject().put("type", "input_image").put("image_url", "data:image/jpeg;base64,$it"))
        }
        val turnEffort = AdaptiveThinking.effectiveChatGptEffort(effort, turn.thinking)
        val baseCap = when (turnEffort) {
            "none", "minimal", "low" -> 2000
            "medium" -> 6000
            "high" -> 12000
            else -> 24000
        }
        val body = JSONObject()
            .put("model", model)
            .put("store", false)
            .put("stream", true)
            .put("instructions", turn.system)
            .put("input", JSONArray().put(JSONObject().put("role", "user").put("content", content)))
            // Reasoning tokens count against max_output_tokens, so a deeper level needs a larger cap.
            .put("max_output_tokens", if (turn.thinking) maxOf(baseCap, 2400) else baseCap)
            .apply {
                if (model.startsWith("gpt-5") || model.startsWith("gpt-6") || model.startsWith("o")) {
                    put("reasoning", JSONObject().put("effort", turnEffort))
                }
            }
            .toString()

        val req = Request.Builder()
            .url("https://api.openai.com/v1/responses")
            .header("Authorization", "Bearer $token")
            .header("Accept", "text/event-stream")
            .post(body.toRequestBody(JSON_MEDIA))
            .build()

        executeCancellable(Http.cloud.newCall(req)) { res ->
            if (!res.isSuccessful) {
                val err = res.body?.string()?.take(300).orEmpty()
                throw PlannerError("ChatGPT HTTP ${res.code} $err".trim())
            }
            val reader = res.body?.charStream()?.buffered() ?: return@executeCancellable
            while (true) {
                coroutineContext.ensureActive()
                val line = reader.readLine() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.substring(5).trim()
                if (data == "[DONE]") break
                val ev = runCatching { JSONObject(data) }.getOrNull() ?: continue
                when (ev.optString("type")) {
                    "response.output_text.delta" -> {
                        val delta = ev.optStringOrNull("delta")
                        if (!delta.isNullOrEmpty()) onText(delta)
                    }
                    "error", "response.failed" -> {
                        val msg = ev.optJSONObject("error")?.optStringOrNull("message")
                            ?: ev.optStringOrNull("message")
                            ?: "ChatGPT error"
                        throw PlannerError(msg)
                    }
                }
            }
        }
    }
}

/**
 * 2. DeepSeek Planner (`deepseek-flash` = DeepSeek-V4.1-Flash) over warm OkHttp HTTP/2 pool.
 * Thinking disabled for instant first-token streaming; prompt-cache-first structure gives $0.003/1M off-peak hits.
 */
class DeepSeekPlanner(private val key: String, private val model: String) : Planner {
    override val name = "deepseek:$model"

    override suspend fun warm(system: String) {
        Http.warmHost("https://api.deepseek.com/")
    }

    override suspend fun stream(turn: Turn, onText: (String) -> Unit) {
        val wantImage = turn.image != null && model !in textOnlyModels
        var emitted = false
        val tracking: (String) -> Unit = { chunk ->
            if (chunk.isNotEmpty()) emitted = true
            onText(chunk)
        }
        try {
            streamOnce(turn, includeImage = wantImage, enableThinking = turn.thinking, onText = tracking)
            // If reasoning consumed the full token cap and produced zero command output, retry fast with thinking off.
            if (turn.thinking && !emitted) {
                L.w("PhoneDive", "DeepSeek thinking turn emitted 0 content -> retrying fast (thinking=false)")
                streamOnce(turn, includeImage = wantImage && model !in textOnlyModels, enableThinking = false, onText = tracking)
            }
        } catch (e: PlannerError) {
            val msg = e.message.orEmpty().lowercase()
            if (!emitted && wantImage && (msg.contains("image_url") || msg.contains("unknown variant") || msg.contains("vision") || msg.contains("http 400"))) {
                // Remember text-only endpoint so subsequent turns skip the wasted 400 retry.
                textOnlyModels.add(model)
                streamOnce(turn, includeImage = false, enableThinking = turn.thinking, onText = tracking)
                if (turn.thinking && !emitted) {
                    streamOnce(turn, includeImage = false, enableThinking = false, onText = tracking)
                }
            } else throw e
        }
    }

    private suspend fun streamOnce(turn: Turn, includeImage: Boolean, enableThinking: Boolean, onText: (String) -> Unit) {
        val userContent: Any = if (includeImage && turn.image != null) {
            JSONArray()
                .put(JSONObject().put("type", "text").put("text", turn.text))
                .put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,${turn.image}")))
        } else {
            turn.text
        }
        val body = JSONObject()
            .put("model", model)
            .put("stream", true)
            .put("max_tokens", if (enableThinking) 3072 else 700)
            .put("thinking", JSONObject().put("type", if (enableThinking) "enabled" else "disabled"))
            .apply { if (!enableThinking) put("temperature", 0.15) }
            .put("messages", JSONArray()
                .put(JSONObject().put("role", "system").put("content", turn.system))
                .put(JSONObject().put("role", "user").put("content", userContent)))
            .toString()

        val req = Request.Builder()
            .url("https://api.deepseek.com/chat/completions")
            .header("Authorization", "Bearer $key")
            .header("Accept", "text/event-stream")
            .post(body.toRequestBody(JSON_MEDIA))
            .build()

        executeCancellable(Http.cloud.newCall(req)) { res ->
            if (!res.isSuccessful) {
                val err = res.body?.string()?.take(300).orEmpty()
                throw PlannerError("DeepSeek HTTP ${res.code} $err".trim())
            }
            val reader = res.body?.charStream()?.buffered() ?: return@executeCancellable
            while (true) {
                coroutineContext.ensureActive()
                val line = reader.readLine() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.substring(5).trim()
                if (data == "[DONE]") break
                val delta = extractChatDeltaContent(data)
                if (!delta.isNullOrEmpty()) onText(delta)
            }
        }
    }

    private companion object {
        val textOnlyModels: MutableSet<String> = java.util.Collections.synchronizedSet(HashSet())
    }
}

/**
 * 3. Gemini Multimodal Planner (Gemini 2.5 / 3.x / 3.8 / 4.x) with native vision+text SSE streaming,
 * per-model `thinkingConfig` compatibility (`thinkingLevel` vs `thinkingBudget`), and automatic 400 fallback.
 */
class GeminiFlashPlanner(private val key: String, private val model: String) : Planner {
    override val name = "gemini:$model"

    override suspend fun warm(system: String) {
        Http.warmHost("https://generativelanguage.googleapis.com/")
    }

    override suspend fun stream(turn: Turn, onText: (String) -> Unit) {
        var emitted = false
        val tracking: (String) -> Unit = { chunk ->
            if (chunk.isNotEmpty()) emitted = true
            onText(chunk)
        }
        val initialMode = learnedThinkingModes[model] ?: GeminiCapabilities.thinkingModeFor(model)
        val startedMs = android.os.SystemClock.uptimeMillis()
        try {
            streamOnce(turn, initialMode, tracking)
            // If thinking exhausted output tokens with 0 visible command text, retry once without thinking.
            if (turn.thinking && !emitted && initialMode != GeminiThinkingMode.NONE) {
                L.w("PhoneDive", "Gemini $model thinking turn emitted 0 content -> retrying fast")
                streamOnce(turn, GeminiThinkingMode.NONE, tracking)
            }
        } catch (e: PlannerError) {
            val msg = e.message.orEmpty().lowercase()
            val thinkingMismatch = !emitted && ("http 400" in msg) && (
                "thinking" in msg || "budget" in msg || "level" in msg || "unknown" in msg || "invalid" in msg
            )
            if (thinkingMismatch) {
                val fallback = when (initialMode) {
                    GeminiThinkingMode.LEVEL -> GeminiThinkingMode.BUDGET
                    GeminiThinkingMode.BUDGET -> GeminiThinkingMode.LEVEL
                    GeminiThinkingMode.NONE -> GeminiThinkingMode.NONE
                }
                if (fallback != initialMode) {
                    try {
                        streamOnce(turn, fallback, tracking)
                        learnedThinkingModes[model] = fallback
                        return
                    } catch (e2: PlannerError) {
                        if (emitted) throw e2
                    }
                }
                if (initialMode != GeminiThinkingMode.NONE) {
                    learnedThinkingModes[model] = GeminiThinkingMode.NONE
                    streamOnce(turn, GeminiThinkingMode.NONE, tracking)
                    return
                }
            }
            throw e
        } finally {
            GeminiStats.recordStep(android.os.SystemClock.uptimeMillis() - startedMs)
        }
    }

    private suspend fun streamOnce(
        turn: Turn,
        thinkingMode: GeminiThinkingMode,
        onText: (String) -> Unit,
    ) {
        val parts = JSONArray().put(JSONObject().put("text", turn.text))
        turn.image?.let {
            parts.put(JSONObject().put("inline_data", JSONObject().put("mime_type", "image/jpeg").put("data", it)))
        }
        val genCfg = JSONObject()
            .put("temperature", 0.15)
            .put("maxOutputTokens", GeminiCapabilities.maxOutputTokens(model, turn.thinking))
        GeminiCapabilities.buildThinkingConfig(model, turn.thinking, thinkingMode)?.let {
            genCfg.put("thinkingConfig", it)
        }
        val body = JSONObject()
            .put("system_instruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", turn.system))))
            .put("contents", JSONArray().put(JSONObject().put("role", "user").put("parts", parts)))
            .put("generationConfig", genCfg)
            .toString()

        val url = "https://generativelanguage.googleapis.com/v1beta/models/$model:streamGenerateContent?alt=sse"
        val req = Request.Builder()
            .url(url)
            .header("x-goog-api-key", key)
            .header("Accept", "text/event-stream")
            .post(body.toRequestBody(JSON_MEDIA))
            .build()

        executeCancellable(Http.cloud.newCall(req)) { res ->
            if (!res.isSuccessful) {
                val err = res.body?.string()?.take(300).orEmpty()
                throw PlannerError("Gemini HTTP ${res.code} $err".trim())
            }
            val reader = res.body?.charStream()?.buffered() ?: return@executeCancellable
            while (true) {
                coroutineContext.ensureActive()
                val line = reader.readLine() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.substring(5).trim()
                if (data.isEmpty() || data == "[DONE]") continue
                val text = runCatching {
                    val partsArr = JSONObject(data).getJSONArray("candidates").getJSONObject(0)
                        .getJSONObject("content").getJSONArray("parts")
                    buildString {
                        for (i in 0 until partsArr.length()) {
                            val p = partsArr.getJSONObject(i)
                            if (!p.optBoolean("thought", false)) {
                                p.optStringOrNull("text")?.let { append(it) }
                            }
                        }
                    }
                }.getOrNull()
                if (!text.isNullOrEmpty()) onText(text)
            }
        }
    }

    private companion object {
        val learnedThinkingModes: MutableMap<String, GeminiThinkingMode> =
            java.util.Collections.synchronizedMap(HashMap())
    }
}

/**
 * 4. Claude Code Subscription Bridge over pooled OkHttp local client (Termux or Mac via adb reverse).
 */
class BridgePlanner(private val base: String, private val model: String, private val effort: String) : Planner {
    override val name = "claude:$model/$effort (bridge)"

    override suspend fun stream(turn: Turn, onText: (String) -> Unit) {
        val json = JSONObject().put("task", turn.task).put("model", model).put("effort", effort)
            .put("system", turn.system).put("text", turn.text)
        turn.image?.let { json.put("image", it) }

        val req = Request.Builder()
            .url(base.trimEnd('/') + "/turn")
            .post(json.toString().toRequestBody(JSON_MEDIA))
            .build()

        executeCancellable(Http.local.newCall(req)) { res ->
            if (!res.isSuccessful) throw PlannerError("Claude bridge HTTP ${res.code} ${res.body?.string()?.take(200).orEmpty()}".trim())
            val reader = res.body?.charStream() ?: return@executeCancellable
            val buf = CharArray(512)
            while (true) {
                coroutineContext.ensureActive()
                val n = reader.read(buf)
                if (n < 0) break
                if (n > 0) onText(String(buf, 0, n))
            }
        }
    }

    override suspend fun warm(system: String) {
        runCatching {
            val json = JSONObject().put("model", model).put("effort", effort).put("system", system)
            val req = Request.Builder().url(base.trimEnd('/') + "/warm").post(json.toString().toRequestBody(JSON_MEDIA)).build()
            Http.local.newCall(req).execute().close()
        }
    }

    override suspend fun end(task: String) {
        runCatching {
            val json = JSONObject().put("task", task)
            val req = Request.Builder().url(base.trimEnd('/') + "/end").post(json.toString().toRequestBody(JSON_MEDIA)).build()
            Http.local.newCall(req).execute().close()
        }
    }
}
