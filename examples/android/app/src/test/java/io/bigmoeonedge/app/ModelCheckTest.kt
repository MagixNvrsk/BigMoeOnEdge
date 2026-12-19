package io.bigmoeonedge.app

import io.bigmoeonedge.app.data.CheckState
import io.bigmoeonedge.app.data.ModelCheck
import io.bigmoeonedge.app.data.Tone
import io.bigmoeonedge.app.data.checkTone
import io.bigmoeonedge.app.data.mayDownload
import io.bigmoeonedge.app.text.Words
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The first run's check of a model: the server's sentence and tone, read and never re-decided. */
class ModelCheckTest {
    private fun check(verdict: String) = ModelCheck.of(JSONObject("""{"id":"m","bytes":1,"model":{"readable":true},"verdict":$verdict}"""))

    @Test
    fun readsTheServersSentenceAndTone() {
        val c = check("""{"downloadable":true,"mode":"streams","disk":"d","memory":"m","fit":"fits","headline":"Fits here","summary":"Runs here.","tone":"ok"}""")
        assertEquals("Runs here.", c.sentence)
        assertEquals(Tone.OK, checkTone(CheckState.Done(c)))
        // An older server has no plain sentence: its headline stands in, and no tone is claimed.
        val old = check("""{"downloadable":true,"mode":"streams","disk":"d","memory":"m","headline":"Fits here"}""")
        assertEquals("Fits here", old.sentence)
        assertEquals("d", old.disk)
        assertEquals("m", old.memory)
        assertEquals(Tone.NONE, checkTone(CheckState.Done(old)))
        assertEquals(Tone.NONE, checkTone(CheckState.Done(c.copy(tone = "a tone this build does not know"))))
        assertEquals(Tone.NONE, checkTone(CheckState.Pending))
        assertEquals(Tone.NONE, checkTone(null))
    }

    @Test
    fun localizesDiskAndMemoryDetailsFromStableCodesAndByteArguments() {
        val json = JSONObject(
            """{"id":"m","bytes":4294967296,"verdict":{"downloadable":false,"disk":"server disk text","disk_code":"insufficient","disk_args":{"needed_bytes":2147483648,"present_bytes":0,"free_bytes":1073741824},"memory":"server memory text","memory_code":"stream_fits","memory_args":{"file_bytes":4294967296,"budget_bytes":2147483648,"resident_bytes":1073741824,"mapped_bytes":0,"token_cycle_bytes":536870912,"session_held_bytes":0,"session_model":"","refusal":"","role":"model"},"summary_code":"no_disk"}}"""
        )

        try {
            Words.setLocale("ru")
            val ru = ModelCheck.of(json)
            assertTrue(ru.disk.contains("Для загрузки нужно"))
            assertTrue(ru.disk.contains("2.0 GiB"))
            assertTrue(ru.disk.contains("1.0 GiB"))
            assertTrue(ru.memory.contains("1.0 GiB"))
            assertTrue(ru.memory.contains("512 MiB"))
            assertTrue(ru.memory.contains("2.0 GiB"))
            assertFalse(ru.disk.contains("server disk text"))
            assertFalse(ru.memory.contains("server memory text"))

            Words.setLocale("en")
            val en = ModelCheck.of(json)
            assertTrue(en.disk.contains("needs 2.0 GiB"))
            assertTrue(en.memory.contains("1.0 GiB"))
            assertTrue(en.memory.contains("512 MiB"))
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun denseModelWithUnknownBudgetDoesNotClaimZeroMemory() {
        val c = check("""{"downloadable":true,"memory":"legacy","memory_code":"dense","memory_args":{"file_bytes":4294967296,"budget_bytes":0}}""")
        assertTrue(c.memory.contains("4.0 GiB"))
        assertTrue(c.memory.contains("could not be measured"))
        assertFalse(c.memory.contains("0 B"))
    }

    @Test
    fun holdsTheDownloadWhileCheckingAndWhereRefused() {
        val ok = check("""{"downloadable":true,"mode":"streams","disk":"","memory":""}""")
        assertFalse(mayDownload(null))
        assertFalse(mayDownload(CheckState.Pending))
        assertTrue(mayDownload(CheckState.Done(ok)))
        assertFalse(mayDownload(CheckState.Done(ok.copy(downloadable = false))))
        // A check that could not be made refuses nothing.
        assertTrue(mayDownload(CheckState.Failed("offline")))
    }
}
