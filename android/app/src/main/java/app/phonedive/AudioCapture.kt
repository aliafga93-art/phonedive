package app.phonedive

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.os.Build

/** Attaches hardware AcousticEchoCanceler, NoiseSuppressor, and AutomaticGainControl safely to an AudioRecord session. */
internal class MicEffects private constructor(
    private val aec: AcousticEchoCanceler?,
    private val ns: NoiseSuppressor?,
    private val agc: AutomaticGainControl?,
) {
    val hasAec: Boolean get() = aec?.enabled == true
    val hasNs: Boolean get() = ns?.enabled == true
    val hasAgc: Boolean get() = agc?.enabled == true

    fun summary(): String = "aec=$hasAec ns=$hasNs agc=$hasAgc"

    fun release() {
        runCatching { aec?.release() }
        runCatching { ns?.release() }
        runCatching { agc?.release() }
    }

    companion object {
        fun attach(
            audioSessionId: Int,
            enableAec: Boolean = true,
            enableNs: Boolean = true,
            enableAgc: Boolean = true,
        ): MicEffects {
            val aec = if (enableAec && AcousticEchoCanceler.isAvailable()) {
                runCatching { AcousticEchoCanceler.create(audioSessionId)?.apply { enabled = true } }.getOrNull()
            } else null
            val ns = if (enableNs && NoiseSuppressor.isAvailable()) {
                runCatching { NoiseSuppressor.create(audioSessionId)?.apply { enabled = true } }.getOrNull()
            } else null
            val agc = if (enableAgc && AutomaticGainControl.isAvailable()) {
                runCatching { AutomaticGainControl.create(audioSessionId)?.apply { enabled = true } }.getOrNull()
            } else null
            return MicEffects(aec, ns, agc)
        }
    }
}

/** Resolves whether live streaming should use full-duplex VOICE_COMMUNICATION + hardware AEC/NS/AGC. */
internal object MicModeResolver {
    fun useDuplex(preference: String, aecAvailable: Boolean): Boolean = when (preference.trim().lowercase()) {
        "comm", "duplex" -> true
        "mic", "raw" -> false
        else -> aecAvailable // "auto": Skydive-grade full-duplex whenever device supports hardware AEC
    }
}

/** Detects wired/USB/Bluetooth headsets to select near-field vs far-field voice noise reduction. */
internal object AudioRouting {
    fun isHeadsetConnected(context: Context): Boolean = runCatching {
        val am = context.getSystemService(AudioManager::class.java) ?: return false
        am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).any { dev ->
            dev.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                dev.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                dev.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                dev.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                dev.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && dev.type == AudioDeviceInfo.TYPE_BLE_HEADSET)
        }
    }.getOrDefault(false)
}

/**
 * Pure SDP helper tuning Opus for low-latency, high-intelligibility voice streaming:
 * - `minptime=10`: 10ms packetization for fastest response and barge-in
 * - `useinbandfec=1`: recovers dropped packets cleanly on Wi-Fi / cellular
 * - `usedtx=0`: prevents clipping soft Arabic/English leading consonants
 * - `maxaveragebitrate=64000`: crisp wideband speech clarity
 */
object SkydiveAudioSdp {
    private val OPUS_RTPMAP = Regex("""^a=rtpmap:(\d+)\s+opus/48000(?:/\d+)?$""", RegexOption.IGNORE_CASE)

    fun tuneOpus(sdp: String, maxBitrateBps: Int = 64_000): String {
        if (sdp.isBlank()) return sdp
        val newline = if ("\r\n" in sdp) "\r\n" else "\n"
        val lines = sdp.split(newline).toMutableList()
        var opusPt: String? = null
        var opusRtpmapIdx = -1
        for (i in lines.indices) {
            val match = OPUS_RTPMAP.matchEntire(lines[i].trim())
            if (match != null) {
                opusPt = match.groupValues[1]
                opusRtpmapIdx = i
                break
            }
        }
        if (opusPt == null) return sdp

        val desired = linkedMapOf(
            "minptime" to "10",
            "useinbandfec" to "1",
            "usedtx" to "0",
            "maxaveragebitrate" to maxBitrateBps.coerceIn(16_000, 128_000).toString(),
        )
        val fmtpPrefix = "a=fmtp:$opusPt "
        val fmtpIdx = lines.indexOfFirst { it.startsWith(fmtpPrefix, ignoreCase = true) }
        if (fmtpIdx >= 0) {
            val existing = lines[fmtpIdx].substring(fmtpPrefix.length).trim()
            val params = LinkedHashMap<String, String>()
            for (part in existing.split(';')) {
                val kv = part.trim()
                if (kv.isEmpty()) continue
                val eq = kv.indexOf('=')
                if (eq > 0) params[kv.substring(0, eq).trim().lowercase()] = kv.substring(eq + 1).trim()
                else params[kv.lowercase()] = ""
            }
            for ((k, v) in desired) params[k] = v
            val joined = params.entries.joinToString(";") { (k, v) -> if (v.isEmpty()) k else "$k=$v" }
            lines[fmtpIdx] = "$fmtpPrefix$joined"
        } else {
            val joined = desired.entries.joinToString(";") { (k, v) -> "$k=$v" }
            lines.add(opusRtpmapIdx + 1, "$fmtpPrefix$joined")
        }
        return lines.joinToString(newline)
    }
}
