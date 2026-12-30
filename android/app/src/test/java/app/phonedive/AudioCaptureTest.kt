package app.phonedive

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AudioCaptureTest {
    @Test fun tuneOpusUpdatesExistingFmtpLineAndPreservesParams() {
        val sdp = listOf(
            "v=0",
            "m=audio 9 UDP/TLS/RTP/SAVPF 111 0",
            "a=rtpmap:111 opus/48000/2",
            "a=fmtp:111 minptime=20;useinbandfec=0;maxplaybackrate=48000",
        ).joinToString("\r\n")

        val tuned = SkydiveAudioSdp.tuneOpus(sdp, maxBitrateBps = 64_000)
        assertTrue(tuned.contains("a=fmtp:111 minptime=10;useinbandfec=1;maxplaybackrate=48000;usedtx=0;maxaveragebitrate=64000"))
        assertTrue("\r\n" in tuned)
    }

    @Test fun tuneOpusInsertsFmtpWhenMissingAndIgnoresNonOpus() {
        val withoutFmtp = "m=audio 9 UDP/TLS/RTP/SAVPF 111\na=rtpmap:111 opus/48000/2"
        val tuned = SkydiveAudioSdp.tuneOpus(withoutFmtp)
        assertTrue(tuned.contains("a=fmtp:111 minptime=10;useinbandfec=1;usedtx=0;maxaveragebitrate=64000"))

        val videoOnly = "m=video 9 UDP/TLS/RTP/SAVPF 96\na=rtpmap:96 VP8/90000"
        assertEquals(videoOnly, SkydiveAudioSdp.tuneOpus(videoOnly))
    }

    @Test fun micModeResolverFollowsAutoAndExplicitPreferences() {
        assertTrue(MicModeResolver.useDuplex("auto", aecAvailable = true))
        assertFalse(MicModeResolver.useDuplex("auto", aecAvailable = false))
        assertTrue(MicModeResolver.useDuplex("comm", aecAvailable = false))
        assertFalse(MicModeResolver.useDuplex("mic", aecAvailable = true))
    }
}
